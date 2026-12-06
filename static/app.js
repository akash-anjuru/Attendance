/* SmartAttend AI — Frontend Controller, Animated Counters, SVG Charts & 3D Hologram */

const state = {
  user: null,
  permissions: new Set(),
  currentPage: "dashboard",
  trendRange: "daily",
  dashboardData: null,
  notifications: [],
  camStream: null,
  camTimer: null,
  enrollStream: null,
  prevMotionFrame: null,
  motionStreak: 0,
  livenessFrames: 0,
  holoMode: "idle",
  holoSecondaryMode: "scanning",
  departments: [],
  students: [],
  sessions: [],
};

// -------------------- Utilities & API --------------------
async function api(url, opts = {}) {
  const res = await fetch(url, { credentials: "same-origin", ...opts });
  if (res.status === 401 && !url.includes("/api/auth/login")) {
    showLogin();
    throw new Error("Session expired. Please sign in.");
  }
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data.detail) msg = data.detail;
    } catch (_) {}
    throw new Error(msg);
  }
  const ct = res.headers.get("content-type") || "";
  return ct.includes("application/json") ? res.json() : res;
}

function toast(message, level = "info") {
  const stack = document.getElementById("toastStack");
  const el = document.createElement("div");
  el.className = "toast-msg";
  const borderCol =
    level === "success" ? "#10B981" : level === "warning" ? "#F59E0B" : level === "error" ? "#EF4444" : "#22D3EE";
  el.style.borderColor = borderCol;
  el.textContent = message;
  stack.prepend(el);
  setTimeout(() => el.remove(), 4200);

  state.notifications.unshift({ time: new Date().toLocaleTimeString(), message, level });
  state.notifications = state.notifications.slice(0, 25);
  renderNotifications();
}

function renderNotifications() {
  document.getElementById("notifCountBadge").textContent = String(state.notifications.length);
  const list = document.getElementById("notifList");
  if (!state.notifications.length) {
    list.innerHTML = '<div class="text-muted small-note">No notifications yet.</div>';
    return;
  }
  list.innerHTML = state.notifications
    .map(
      (n) => `<div class="notif-item"><strong>${escapeHtml(n.time)}</strong><div>${escapeHtml(n.message)}</div></div>`
    )
    .join("");
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function animateCounter(el, target, decimals = 0, duration = 650) {
  if (!el) return;
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const endVal = Number(target) || 0;
  if (reduced) {
    el.textContent = decimals ? endVal.toFixed(decimals) : String(Math.round(endVal));
    return;
  }
  const startVal = Number(el.dataset.val || 0);
  el.dataset.val = String(endVal);
  const startTime = performance.now();
  function step(now) {
    const t = Math.min(1, (now - startTime) / duration);
    const eased = 1 - Math.pow(1 - t, 3);
    const cur = startVal + (endVal - startVal) * eased;
    el.textContent = decimals ? cur.toFixed(decimals) : String(Math.round(cur));
    if (t < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

// -------------------- 3D Holographic Face Wireframe --------------------
function initHoloCanvas(canvasId, getMode) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const nodes = [];
  const edges = [];
  const latCount = 7;
  const lonCount = 12;
  for (let i = 0; i <= latCount; i++) {
    const v = (i / latCount) * Math.PI - Math.PI / 2;
    const y = Math.sin(v) * 1.18;
    const rBase = Math.cos(v);
    const taper = v > 0.3 ? 0.78 : 0.92;
    for (let j = 0; j < lonCount; j++) {
      const u = (j / lonCount) * Math.PI * 2;
      nodes.push([Math.sin(u) * rBase * taper, y, Math.cos(u) * rBase * 0.85]);
    }
  }
  for (let i = 0; i < latCount; i++) {
    for (let j = 0; j < lonCount; j++) {
      const cur = i * lonCount + j;
      edges.push([cur, i * lonCount + ((j + 1) % lonCount)]);
      edges.push([cur, (i + 1) * lonCount + j]);
    }
  }
  function addFeature(pts, closed) {
    const start = nodes.length;
    pts.forEach((p) => nodes.push(p));
    for (let k = 0; k < pts.length - 1; k++) edges.push([start + k, start + k + 1]);
    if (closed) edges.push([start + pts.length - 1, start]);
  }
  addFeature([[-0.42,-0.16,0.80],[-0.26,-0.22,0.85],[-0.14,-0.16,0.84],[-0.26,-0.10,0.83]], true);
  addFeature([[0.14,-0.16,0.84],[0.26,-0.22,0.85],[0.42,-0.16,0.80],[0.26,-0.10,0.83]], true);
  addFeature([[0.0,-0.25,0.88],[0.0,0.02,0.99],[-0.11,0.12,0.89],[0.0,0.15,0.95],[0.11,0.12,0.89]], false);
  addFeature([[-0.24,0.38,0.82],[-0.08,0.34,0.88],[0.08,0.34,0.88],[0.24,0.38,0.82],[0.08,0.45,0.86],[-0.08,0.45,0.86]], true);

  const particles = Array.from({ length: 24 }, (_, idx) => ({
    x: Math.random(),
    y: Math.random(),
    r: 1.0 + (idx % 3) * 0.65,
    vy: -0.0007 - Math.random() * 0.001,
    alpha: 0.3 + Math.random() * 0.5,
  }));

  let angle = 0.25;
  let scanPhase = 0;

  function paletteFor(mode) {
    if (mode === "verified") return { primary: "#10B981", glow: "#34D399" };
    if (mode === "unknown") return { primary: "#F59E0B", glow: "#EF4444" };
    if (mode === "liveness_failed") return { primary: "#EF4444", glow: "#F59E0B" };
    if (mode === "scanning" || mode === "detected") return { primary: "#22D3EE", glow: "#38BDF8" };
    return { primary: "#3B82F6", glow: "#22D3EE" };
  }

  function frame() {
    const rect = canvas.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      const dpr = window.devicePixelRatio || 1;
      if (canvas.width !== Math.round(rect.width * dpr)) {
        canvas.width = Math.round(rect.width * dpr);
        canvas.height = Math.round(rect.height * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const w = rect.width;
      const h = rect.height;
      ctx.clearRect(0, 0, w, h);

      const mode = getMode();
      const pal = paletteFor(mode);
      const cx = w / 2;
      const cy = h * 0.5;
      const scale = Math.min(w, h) * 0.3;

      particles.forEach((p) => {
        if (!reduced) {
          p.y += p.vy;
          if (p.y < 0) p.y = 1;
        }
        ctx.beginPath();
        ctx.arc(p.x * w, p.y * h, p.r, 0, Math.PI * 2);
        ctx.fillStyle = pal.glow;
        ctx.globalAlpha = p.alpha * 0.5;
        ctx.fill();
      });
      ctx.globalAlpha = 1;

      ctx.save();
      ctx.strokeStyle = pal.primary;
      ctx.globalAlpha = 0.38;
      ctx.lineWidth = 1.4;
      ctx.setLineDash([6, 6]);
      ctx.beginPath();
      ctx.ellipse(cx, cy, scale * 1.48, scale * 0.4, 0.22, 0, Math.PI * 2);
      ctx.stroke();
      ctx.strokeStyle = pal.glow;
      ctx.beginPath();
      ctx.ellipse(cx, cy, scale * 1.56, scale * 0.36, -0.26, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();

      const rotY = reduced ? 0.3 : Math.sin(angle * 0.65) * 0.52;
      const rotX = reduced ? 0.05 : Math.cos(angle * 0.4) * 0.08;
      const proj = nodes.map(([x0, y0, z0]) => {
        const cy1 = Math.cos(rotY), sy1 = Math.sin(rotY);
        const x1 = x0 * cy1 - z0 * sy1;
        const z1 = x0 * sy1 + z0 * cy1;
        const cx1 = Math.cos(rotX), sx1 = Math.sin(rotX);
        const y2 = y0 * cx1 - z1 * sx1;
        const z2 = y0 * sx1 + z1 * cx1;
        const p = 3.2 / (3.2 - z2);
        return [cx + x1 * scale * p, cy + y2 * scale * p, z2];
      });

      ctx.lineWidth = 1.05;
      edges.forEach(([a, b]) => {
        const pa = proj[a], pb = proj[b];
        const depth = (pa[2] + pb[2]) * 0.5;
        ctx.strokeStyle = depth > 0.2 ? pal.glow : pal.primary;
        ctx.globalAlpha = depth > 0 ? 0.75 : 0.22;
        ctx.beginPath();
        ctx.moveTo(pa[0], pa[1]);
        ctx.lineTo(pb[0], pb[1]);
        ctx.stroke();
      });

      proj.forEach(([px, py, pz]) => {
        if (pz > 0.05) {
          ctx.beginPath();
          ctx.arc(px, py, 1.7, 0, Math.PI * 2);
          ctx.fillStyle = pal.glow;
          ctx.globalAlpha = 0.85;
          ctx.fill();
        }
      });
      ctx.globalAlpha = 1;

      if (mode !== "idle") {
        const sweepY = cy - scale * 1.2 + ((Math.sin(scanPhase) + 1) * 0.5) * (scale * 2.4);
        const grad = ctx.createLinearGradient(cx - scale * 1.4, sweepY, cx + scale * 1.4, sweepY);
        grad.addColorStop(0, "transparent");
        grad.addColorStop(0.5, pal.glow);
        grad.addColorStop(1, "transparent");
        ctx.strokeStyle = grad;
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.moveTo(cx - scale * 1.45, sweepY);
        ctx.lineTo(cx + scale * 1.45, sweepY);
        ctx.stroke();
      }

      if (!reduced) {
        angle += mode === "detected" || mode === "scanning" ? 0.042 : 0.02;
        scanPhase += 0.06;
      }
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

// -------------------- Auth & Navigation --------------------
function showLogin() {
  stopRecognitionCamera();
  stopEnrollCamera();
  document.getElementById("loginView").classList.remove("hidden");
  document.getElementById("appShell").classList.add("hidden");
}

function showApp(userPayload) {
  state.user = userPayload.user;
  state.permissions = new Set(userPayload.permissions || []);
  document.getElementById("loginView").classList.add("hidden");
  document.getElementById("appShell").classList.remove("hidden");
  document.getElementById("adminDisplayName").textContent = state.user.full_name;
  document.getElementById("adminRoleLabel").textContent = state.user.role;
  document.getElementById("adminAvatar").textContent = (state.user.full_name || "A")[0].toUpperCase();
  document.getElementById("sidebarEnvBadge").textContent = userPayload.is_vercel ? "VERCEL CLOUD" : "LOCAL ENGINE";
  document.getElementById("settingsRolePill").innerHTML = `<span class="dot dot-green"></span>ROLE: ${escapeHtml(state.user.role.toUpperCase())}`;
  navigateTo("dashboard");
}

function navigateTo(page) {
  if (page !== "recognition") stopRecognitionCamera();
  if (page !== "students") stopEnrollCamera();
  state.currentPage = page;

  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.page === page));
  document.querySelectorAll(".page-section").forEach((s) => s.classList.toggle("active", s.id === `page-${page}`));
  document.getElementById("sidebar").classList.remove("open");

  if (page === "dashboard") loadDashboard();
  else if (page === "recognition") loadRecognitionPage();
  else if (page === "students") loadStudentsPage();
  else if (page === "attendance") loadAttendancePage();
  else if (page === "reports") loadReportsPage();
  else if (page === "settings") loadSettingsPage();
}

// -------------------- 1. Dashboard (RevenuePulse-Inspired) --------------------
async function loadDashboard() {
  try {
    const data = await api("/api/dashboard/overview");
    state.dashboardData = data;
    const k = data.kpis;

    animateCounter(document.getElementById("kpiTotalStudents"), k.total_students);
    animateCounter(document.getElementById("kpiPresentToday"), k.present_today);
    animateCounter(document.getElementById("kpiEntries"), k.total_entries);
    animateCounter(document.getElementById("kpiExits"), k.total_exits);
    animateCounter(document.getElementById("kpiOverallPct"), k.overall_attendance_pct, 1);
    animateCounter(document.getElementById("kpiAbsentToday"), k.absent_today);

    document.getElementById("kpiEnrolledBadge").textContent = `${k.enrolled_students} face-ready`;
    document.getElementById("kpiPendingNote").textContent =
      data.pending_biometrics_count > 0
        ? `${data.pending_biometrics_count} pending face enrollment`
        : "All active students enrolled";
    document.getElementById("kpiLateBadge").textContent = `${k.late_today} late`;
    document.getElementById("kpiTodayDate").textContent = `Date: ${k.date}`;
    document.getElementById("kpiLeaveBadge").textContent = `${k.leave_today} leave`;
    document.getElementById("kpiAlertThreshBadge").textContent = `Alert < ${data.low_threshold}%`;
    document.getElementById("kpiSessionState").textContent = k.sessions_ended ? "Session Ended" : "Session Active";
    document.getElementById("donutDateChip").textContent = k.date;

    renderDotMatrix(k.present_today, Math.max(k.total_students, 1));
    renderDonutChart(k);
    renderFlowChart();
    renderDepartmentBars(data.department_summary);
    renderBubbleCluster(k);
    renderRecentActivity(data.recent_activity);
    renderLowAlertsTable(data.low_attendance_alerts, data.low_threshold);
  } catch (err) {
    toast(err.message, "error");
  }
}

function renderDotMatrix(present, total) {
  const wrap = document.getElementById("kpiDotMatrix");
  const totalDots = 36;
  const lit = Math.round((Math.min(present, total) / Math.max(total, 1)) * totalDots);
  wrap.innerHTML = Array.from({ length: totalDots }, (_, i) => `<span class="led-dot ${i < lit ? "on" : ""}"></span>`).join("");
}

function renderDonutChart(k) {
  const onTime = Math.max(0, k.present_today - k.late_today);
  const items = [
    { label: "On Time", val: onTime, color: "#10B981" },
    { label: "Late", val: k.late_today, color: "#F59E0B" },
    { label: "Leave", val: k.leave_today, color: "#6366F1" },
    { label: "Absent", val: k.absent_today, color: "#EF4444" },
  ];
  const sum = items.reduce((a, b) => a + b.val, 0);
  const r = 68;
  const circ = 2 * Math.PI * r;
  let offset = 0;
  const circles = sum
    ? items
        .map((it) => {
          const frac = it.val / sum;
          const dash = frac * circ;
          const el = `<circle cx="95" cy="95" r="${r}" fill="none" stroke="${it.color}" stroke-width="20" stroke-dasharray="${dash} ${circ - dash}" stroke-dashoffset="${-offset}" transform="rotate(-90 95 95)" />`;
          offset += dash;
          return el;
        })
        .join("")
    : `<circle cx="95" cy="95" r="${r}" fill="none" stroke="#26364F" stroke-width="20" />`;

  document.getElementById("donutChartWrap").innerHTML = `
    <svg viewBox="0 0 190 190">
      ${circles}
      <text x="95" y="90" text-anchor="middle" fill="#F8FAFC" font-size="24" font-weight="800">${k.present_today}</text>
      <text x="95" y="112" text-anchor="middle" fill="#94A3B8" font-size="11" font-weight="600">PRESENT TODAY</text>
    </svg>
  `;
  document.getElementById("donutLegend").innerHTML = items
    .map((it) => {
      const pct = sum ? ((it.val / sum) * 100).toFixed(1) : "0.0";
      return `<div class="legend-row">
        <span class="legend-left"><span class="dot" style="background:${it.color}"></span>${it.label}</span>
        <span class="legend-val">${it.val} <span class="text-muted">(${pct}%)</span></span>
      </div>`;
    })
    .join("");
}

function renderFlowChart() {
  const data = state.dashboardData;
  if (!data) return;
  const rows =
    state.trendRange === "daily"
      ? data.daily_trend
      : state.trendRange === "weekly"
      ? data.weekly_trend
      : data.monthly_trend;
  const xKey = state.trendRange === "daily" ? "date" : state.trendRange === "weekly" ? "week" : "month";

  const totals = rows.map((r) => (r.Present || 0) + (r.Late || 0));
  const peak = totals.length ? Math.max(...totals) : 0;
  const avg = totals.length ? (totals.reduce((a, b) => a + b, 0) / totals.length).toFixed(1) : "0.0";
  const lateSum = rows.reduce((a, r) => a + (r.Late || 0), 0);
  const absSum = rows.reduce((a, r) => a + (r.Absent || 0), 0);

  document.getElementById("flowStageMetrics").innerHTML = `
    <div class="flow-stat"><div class="flow-stat-lbl">1. Peak Attended</div><div class="flow-stat-val">${peak}</div></div>
    <div class="flow-stat"><div class="flow-stat-lbl">2. Period Average</div><div class="flow-stat-val">${avg}</div></div>
    <div class="flow-stat"><div class="flow-stat-lbl">3. Late Count</div><div class="flow-stat-val text-amber">${lateSum}</div></div>
    <div class="flow-stat"><div class="flow-stat-lbl">4. Absent Count</div><div class="flow-stat-val">${absSum}</div></div>
  `;

  const wrap = document.getElementById("flowChartWrap");
  if (!rows.length) {
    wrap.innerHTML = `<div class="text-muted small-note" style="padding:45px 0; text-align:center;">No attendance trend records yet.</div>`;
    return;
  }

  const w = 620, h = 195, padL = 36, padR = 16, padT = 18, padB = 28;
  const maxY = Math.max(1, ...totals);
  const stepX = rows.length > 1 ? (w - padL - padR) / (rows.length - 1) : 0;
  const pts = rows.map((r, i) => {
    const val = (r.Present || 0) + (r.Late || 0);
    const x = rows.length === 1 ? (w / 2) : padL + i * stepX;
    const y = padT + (1 - val / maxY) * (h - padT - padB);
    return { x, y, val, label: String(r[xKey]).slice(-5) };
  });

  let dLine = `M ${pts[0].x},${pts[0].y}`;
  for (let i = 1; i < pts.length; i++) {
    const cx = (pts[i - 1].x + pts[i].x) / 2;
    dLine += ` C ${cx},${pts[i - 1].y} ${cx},${pts[i].y} ${pts[i].x},${pts[i].y}`;
  }
  const dArea = `${dLine} L ${pts[pts.length - 1].x},${h - padB} L ${pts[0].x},${h - padB} Z`;

  const yTicks = [0, Math.round(maxY / 2), maxY]
    .map((v) => {
      const y = padT + (1 - v / maxY) * (h - padT - padB);
      return `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#26364F" stroke-dasharray="3 3" />
              <text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="#94A3B8" font-size="10">${v}</text>`;
    })
    .join("");

  const xTicks = pts
    .filter((_, i) => i === 0 || i === pts.length - 1 || i % Math.max(1, Math.floor(pts.length / 5)) === 0)
    .map((p) => `<text x="${p.x}" y="${h - 8}" text-anchor="middle" fill="#CBD5E1" font-size="10">${escapeHtml(p.label)}</text>`)
    .join("");

  const circles = pts
    .map((p) => `<circle cx="${p.x}" cy="${p.y}" r="3.5" fill="#22D3EE"><title>${escapeHtml(p.label)}: ${p.val}</title></circle>`)
    .join("");

  wrap.innerHTML = `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
    <defs>
      <linearGradient id="flowGrad" x1="0" y1="0" x2="1" y2="0">
        <stop offset="0%" stop-color="#6366F1" />
        <stop offset="55%" stop-color="#38BDF8" />
        <stop offset="100%" stop-color="#10B981" />
      </linearGradient>
    </defs>
    ${yTicks}
    <path d="${dArea}" fill="url(#flowGrad)" opacity="0.28" />
    <path d="${dLine}" fill="none" stroke="url(#flowGrad)" stroke-width="3" />
    ${circles}
    ${xTicks}
  </svg>`;
}

function renderDepartmentBars(depts) {
  const wrap = document.getElementById("deptBarsWrap");
  if (!depts.length) {
    wrap.innerHTML = '<div class="text-muted small-note">No department attendance records yet.</div>';
    return;
  }
  wrap.innerHTML = depts
    .map(
      (d) => `<div class="dept-row">
        <span class="dept-name" title="${escapeHtml(d.department_name)}">${escapeHtml(d.department_name)}</span>
        <div class="dept-track"><div class="dept-fill" style="width:${Math.min(100, d["Attendance %"])}%"></div></div>
        <span class="dept-pct">${Number(d["Attendance %"]).toFixed(0)}%</span>
      </div>`
    )
    .join("");
}

function renderBubbleCluster(k) {
  const total = Math.max(1, k.total_students);
  const enrolledPct = Math.round((k.enrolled_students / total) * 100);
  const presentPct = Math.round((k.present_today / total) * 100);
  const pendingPct = Math.max(0, 100 - enrolledPct);
  document.getElementById("bubbleClusterWrap").innerHTML = `
    <div class="bubble" style="width:108px;height:108px;background:linear-gradient(135deg,#6366F1,#3B82F6);">
      ${enrolledPct}%<span>Face Enrolled</span>
    </div>
    <div class="bubble" style="width:94px;height:94px;background:linear-gradient(135deg,#10B981,#059669);">
      ${presentPct}%<span>Present Today</span>
    </div>
    <div class="bubble" style="width:76px;height:76px;background:linear-gradient(135deg,#22D3EE,#0284C7);">
      ${pendingPct}%<span>Pending</span>
    </div>
  `;
}

function renderRecentActivity(rows) {
  const wrap = document.getElementById("recentActivityFeed");
  if (!rows.length) {
    wrap.innerHTML = '<div class="text-muted small-note">No check-ins recorded yet.</div>';
    return;
  }
  wrap.innerHTML = rows
    .map((r) => {
      const dotCls = r.Status === "Present" ? "dot-green" : r.Status === "Late" ? "dot-amber" : "dot-red";
      return `<div class="activity-item">
        <div><span class="dot ${dotCls}"></span> <strong>${escapeHtml(r.Name)}</strong> <span class="text-muted">#${r["Student ID"]}</span></div>
        <div class="text-muted">${escapeHtml(r.Mode)} · ${escapeHtml(r.Time)}</div>
      </div>`;
    })
    .join("");
}

function renderLowAlertsTable(alerts, thresh) {
  document.getElementById("lowAlertSummary").textContent = alerts.length
    ? `${alerts.length} student(s) below ${thresh}%`
    : `All students >= ${thresh}%`;
  const wrap = document.getElementById("lowAlertTableWrap");
  if (!alerts.length) {
    wrap.innerHTML = `<div class="alert alert-success">All students with recorded sessions meet the ${thresh}% threshold.</div>`;
    return;
  }
  renderDataTable(wrap, ["Student ID", "Name", "Department", "Present", "Absent", "Attendance %"], alerts);
}

function renderDataTable(container, cols, rows, onRowClick = null) {
  if (!rows.length) {
    container.innerHTML = '<div class="text-muted small-note">No records found.</div>';
    return;
  }
  const head = cols.map((c) => `<th>${escapeHtml(c)}</th>`).join("");
  const body = rows
    .map(
      (r, idx) =>
        `<tr data-idx="${idx}" class="${onRowClick ? "clickable-row" : ""}">${cols
          .map((c) => `<td>${escapeHtml(r[c] ?? "")}</td>`)
          .join("")}</tr>`
    )
    .join("");
  container.innerHTML = `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
  if (onRowClick) {
    container.querySelectorAll("tbody tr").forEach((tr) => {
      tr.addEventListener("click", () => onRowClick(rows[Number(tr.dataset.idx)]));
    });
  }
}

// -------------------- 2. 3D Face Recognition --------------------
async function loadRecognitionPage() {
  try {
    const data = await api("/api/recognition/status");
    document.getElementById("recEngineMeta").textContent =
      `Detector: ${data.detector_backend.toUpperCase()} | Recognizer: ${data.recognizer_backend.toUpperCase()} | Enrolled: ${data.enrolled_count}`;
    document.getElementById("headerEngineText").textContent =
      `${data.detector_backend.toUpperCase()} + ${data.recognizer_backend.toUpperCase()} READY`;
    document.getElementById("recRequireLiveness").checked = !!data.liveness_enabled;

    const sel = document.getElementById("recSessionSelect");
    sel.innerHTML = data.sessions
      .map((s) => `<option value="${s.session_id}">${escapeHtml(s.name)} (${s.start_time}–${s.end_time})</option>`)
      .join("");

    const pendingBanner = document.getElementById("pendingEnrollBanner");
    if (data.pending_students && data.pending_students.length) {
      const names = data.pending_students.map((s) => `${s.full_name} (#${s.student_id})`).join(", ");
      pendingBanner.innerHTML = `Registered student(s) without face embeddings yet: <strong>${escapeHtml(names)}</strong>. Enroll a face photo or click <strong>Sync Photos &amp; Train Recognizer</strong>.`;
      pendingBanner.classList.remove("hidden");
    } else {
      pendingBanner.classList.add("hidden");
    }
  } catch (err) {
    toast(err.message, "error");
  }
}

function setHoloUI(mode, title, sub, scoreText) {
  state.holoMode = mode;
  const stage = document.getElementById("camStageCard");
  stage.className = `glass-card cam-stage-card cam-state-${mode}`;

  const badges = {
    idle: ["dot-blue", "STANDBY // READY"],
    scanning: ["dot-cyan", "SCANNING // ACTIVE"],
    detected: ["dot-cyan", "FACE LOCK // LIVENESS"],
    verified: ["dot-green", "IDENTITY VERIFIED"],
    unknown: ["dot-amber", "UNKNOWN SUBJECT"],
    liveness_failed: ["dot-red", "LIVENESS REJECTED"],
  };
  const [dotCls, label] = badges[mode] || badges.idle;
  document.getElementById("holoStateBadge").innerHTML = `<span class="dot ${dotCls}"></span>${label}`;
  document.getElementById("holoScoreChip").textContent = scoreText || "3D MESH";
  document.getElementById("holoTitle").textContent = title;
  document.getElementById("holoSub").textContent = sub;
}

async function startRecognitionCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    toast("Browser camera API unavailable; use Photo Recognition fallback below.", "warning");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
    state.camStream = stream;
    const video = document.getElementById("recVideo");
    video.srcObject = stream;
    await video.play();

    document.getElementById("camStandbyOverlay").classList.add("hidden");
    document.getElementById("startCamBtn").disabled = true;
    document.getElementById("stopCamBtn").disabled = false;
    document.getElementById("recCamStatusPill").innerHTML = '<span class="dot dot-green"></span>CAMERA ONLINE';
    state.prevMotionFrame = null;
    state.motionStreak = 0;
    state.livenessFrames = 0;
    setHoloUI("scanning", "AI Vision Neural Scanner", "Looking for face in camera feed...", "SCANNING");

    let busy = false;
    state.camTimer = setInterval(async () => {
      if (busy || !state.camStream || video.videoWidth === 0) return;
      busy = true;
      try {
        await processLiveWebcamFrame(video);
      } finally {
        busy = false;
      }
    }, 550);
  } catch (err) {
    toast("Could not access webcam: " + err.message, "error");
    document.getElementById("recCamStatusPill").innerHTML = '<span class="dot dot-red"></span>CAMERA BLOCKED';
  }
}

function stopRecognitionCamera() {
  if (state.camTimer) {
    clearInterval(state.camTimer);
    state.camTimer = null;
  }
  if (state.camStream) {
    state.camStream.getTracks().forEach((t) => t.stop());
    state.camStream = null;
  }
  const standby = document.getElementById("camStandbyOverlay");
  if (standby) standby.classList.remove("hidden");
  const startBtn = document.getElementById("startCamBtn");
  const stopBtn = document.getElementById("stopCamBtn");
  if (startBtn) startBtn.disabled = false;
  if (stopBtn) stopBtn.disabled = true;
  const pill = document.getElementById("recCamStatusPill");
  if (pill) pill.innerHTML = '<span class="dot dot-muted"></span>CAMERA STANDBY';
  setHoloUI("idle", "AI Vision Neural Scanner", "Awaiting camera stream...", "3D MESH");
}

function computeClientMotion(video) {
  const probe = document.createElement("canvas");
  probe.width = 48;
  probe.height = 36;
  const pctx = probe.getContext("2d");
  pctx.drawImage(video, 0, 0, 48, 36);
  const data = pctx.getImageData(0, 0, 48, 36).data;
  let diff = 0;
  if (state.prevMotionFrame) {
    for (let i = 0; i < data.length; i += 4) {
      diff += Math.abs(data[i] - state.prevMotionFrame[i]);
    }
    diff /= data.length / 4;
  } else {
    diff = 3.0;
  }
  state.prevMotionFrame = data;
  state.livenessFrames += 1;
  if (diff < 0.7) state.motionStreak += 1;
  else state.motionStreak = Math.max(0, state.motionStreak - 1);

  const failed = state.motionStreak >= 14;
  const verified = !failed && state.livenessFrames >= 2 && diff >= 0.7;
  return { diff: diff.toFixed(1), failed, verified };
}

async function processLiveWebcamFrame(video) {
  const canvas = document.getElementById("recOverlayCanvas");
  const w = video.videoWidth || 640;
  const h = video.videoHeight || 480;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");

  // Draw mirrored webcam frame
  ctx.save();
  ctx.translate(w, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(video, 0, 0, w, h);
  ctx.restore();

  const b64 = canvas.toDataURL("image/jpeg", 0.85);
  const requireLiveness = document.getElementById("recRequireLiveness").checked;
  const motion = computeClientMotion(video);
  const mode = document.querySelector('input[name="recMode"]:checked')?.value || "Entry";
  const sessionId = Number(document.getElementById("recSessionSelect").value) || null;

  document.getElementById("recLivenessTelemetry").textContent = requireLiveness
    ? motion.failed
      ? "Liveness: Static feed detected!"
      : motion.verified
      ? `Liveness: Motion OK (Δ=${motion.diff})`
      : "Liveness: Move slightly to verify..."
    : "Liveness: Bypassed";

  try {
    const resp = await api("/api/recognition/frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image_base64: b64,
        mode,
        session_id: sessionId,
        require_liveness: requireLiveness,
        liveness_verified: requireLiveness ? motion.verified : true,
        liveness_failed: requireLiveness ? motion.failed : false,
      }),
    });

    drawDetectionsOverlay(ctx, resp.detections);
    updateRecognitionUI(resp);
  } catch (err) {
    document.getElementById("recEventBanner").textContent = err.message;
  }
}

function drawDetectionsOverlay(ctx, detections) {
  (detections || []).forEach((d) => {
    const [x, y, w, h] = d.bbox;
    const color = d.recognized ? "#10B981" : "#EF4444";
    const seg = Math.max(14, Math.min(w, h) / 4);

    ctx.strokeStyle = color;
    ctx.lineWidth = 1.2;
    ctx.strokeRect(x, y, w, h);

    ctx.lineWidth = 3.2;
    ctx.beginPath();
    ctx.moveTo(x, y + seg); ctx.lineTo(x, y); ctx.lineTo(x + seg, y);
    ctx.moveTo(x + w - seg, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + seg);
    ctx.moveTo(x, y + h - seg); ctx.lineTo(x, y + h); ctx.lineTo(x + seg, y + h);
    ctx.moveTo(x + w - seg, y + h); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w, y + h - seg);
    ctx.stroke();

    // 5-pt facial landmarks
    (d.landmarks_5pt || []).forEach(([lx, ly]) => {
      ctx.beginPath();
      ctx.arc(lx, ly, 3.2, 0, Math.PI * 2);
      ctx.fillStyle = "#22D3EE";
      ctx.fill();
    });

    const label = d.recognized
      ? `${d.full_name} (ID ${d.student_id}) | ${d.score.toFixed(2)}`
      : "Unknown Subject";
    ctx.font = "bold 14px sans-serif";
    const tw = Math.max(w, ctx.measureText(label).width + 14);
    const ty = Math.max(26, y);
    ctx.fillStyle = color;
    ctx.fillRect(x, ty - 26, tw, 26);
    ctx.fillStyle = "#FFFFFF";
    ctx.fillText(label, x + 7, ty - 8);
  });
}

function updateRecognitionUI(resp) {
  document.getElementById("recConfidenceBar").style.width = `${resp.confidence_pct}%`;
  document.getElementById("recConfidenceLabel").textContent = resp.score_text || "Scanning...";

  const idCard = document.getElementById("verifiedIdentityCard");
  if (resp.holo_state === "verified" && resp.primary_subject) {
    const s = resp.primary_subject;
    setHoloUI("verified", `${s.full_name} (#${s.student_id})`, `${s.department_name || "General"} — ${s.attendance_message || "Verified"}`, `${resp.confidence_pct}%`);
    idCard.innerHTML = `<div class="text-green small-note">VERIFIED STUDENT</div>
      <h4 style="margin:4px 0">${escapeHtml(s.full_name)} <span class="text-cyan">#${s.student_id}</span></h4>
      <div class="text-muted small-note">Dept: ${escapeHtml(s.department_name || "General")} | Status: ${escapeHtml(s.attendance_status || "Verified")}</div>`;
    idCard.classList.remove("hidden");
  } else if (resp.holo_state === "unknown") {
    setHoloUI("unknown", "Unregistered Subject", "No match above confidence threshold.", `${resp.confidence_pct}%`);
    idCard.classList.add("hidden");
  } else if (resp.holo_state === "liveness_failed") {
    setHoloUI("liveness_failed", "Verification Rejected", "Suspicious static presentation detected.", "BLOCKED");
    idCard.classList.add("hidden");
  } else if (resp.holo_state === "detected") {
    setHoloUI("detected", "Face Locked", "Verifying facial motion & embeddings...", "LOCKED");
  } else {
    setHoloUI("scanning", "AI Vision Neural Scanner", "Sweeping camera field...", "SCANNING");
  }

  const banner = document.getElementById("recEventBanner");
  if (resp.events && resp.events.length) {
    const ev = resp.events[0];
    banner.className = `alert alert-${ev.level === "success" ? "success" : ev.level === "warning" ? "warn" : "info"}`;
    banner.textContent = ev.message;
    if (ev.marked) toast(ev.message, "success");
  }
}

// -------------------- 3. Students Page --------------------
async function loadStudentsPage() {
  try {
    state.departments = await api("/api/departments");
    const deptOpts = state.departments.map((d) => `<option value="${d.dept_id}">${escapeHtml(d.name)} (${d.code})</option>`).join("");
    document.getElementById("regDept").innerHTML = deptOpts;
    document.getElementById("editDept").innerHTML = deptOpts;
    document.getElementById("stuDeptFilter").innerHTML = `<option value="">All Departments</option>${deptOpts}`;
    document.getElementById("attDeptFilter").innerHTML = `<option value="">All Departments</option>${deptOpts}`;
    document.getElementById("repDeptFilter").innerHTML = `<option value="">All Departments</option>${deptOpts}`;

    const today = new Date().toISOString().slice(0, 10);
    if (!document.getElementById("regEnrollDate").value) document.getElementById("regEnrollDate").value = today;

    await refreshStudentTable();
  } catch (err) {
    toast(err.message, "error");
  }
}

async function refreshStudentTable() {
  const q = document.getElementById("stuSearchInput").value.trim();
  const deptId = document.getElementById("stuDeptFilter").value;
  const onlyActive = document.getElementById("stuActiveOnly").checked;
  const params = new URLSearchParams({ q, only_active: String(onlyActive) });
  if (deptId) params.set("department_id", deptId);

  const rows = await api(`/api/students?${params.toString()}`);
  state.students = rows;
  document.getElementById("stuCountChip").textContent = `${rows.length} student(s)`;

  const mapped = rows.map((s) => ({
    ID: s.student_id,
    Name: s.full_name,
    Department: s.department_name,
    Consent: s.biometric_consent ? "Yes" : "No",
    "Face Ready": s.face_enrolled ? `Yes (${s.sample_count})` : "Pending",
    Embeddings: s.embedding_count,
  }));

  renderDataTable(
    document.getElementById("stuTableWrap"),
    ["ID", "Name", "Department", "Consent", "Face Ready", "Embeddings"],
    mapped,
    (row) => inspectStudent(row.ID)
  );

  const allOpts = rows.map((s) => `<option value="${s.student_id}">${s.student_id} — ${escapeHtml(s.full_name)}</option>`).join("");
  document.getElementById("enrollStudentSelect").innerHTML = allOpts;
  document.getElementById("manageStudentSelect").innerHTML = allOpts;
  if (rows.length) populateEditStudentForm(rows[0].student_id);
}

async function inspectStudent(studentId) {
  const data = await api(`/api/students/${studentId}`);
  const s = data.student;
  const photo = data.profile_photo_data_url
    ? `<img src="${data.profile_photo_data_url}" style="width:92px;height:92px;object-fit:cover;border-radius:12px;border:1px solid var(--border);" />`
    : "";
  const histRows = data.history.slice(0, 10).map((h) => ({ Date: h.date, Time: h.time, Mode: h.mode, Status: h.status }));
  const box = document.getElementById("stuProfileInspector");
  box.innerHTML = `
    <div style="display:flex;gap:14px;align-items:center;margin-bottom:12px;">
      ${photo}
      <div>
        <h3 style="margin:0">${escapeHtml(s.full_name)} <span class="text-cyan">#${s.student_id}</span></h3>
        <div class="text-muted small-note">${escapeHtml(s.department_name || "General")} · Year ${escapeHtml(s.academic_year || "-")} · Sec ${escapeHtml(s.section || "-")}</div>
        <div class="text-muted small-note">Consent: <strong>${s.biometric_consent ? "Granted" : "Missing"}</strong> | Face Enrolled: <strong>${s.face_enrolled ? "Yes" : "No"}</strong> (${s.sample_count} samples)</div>
      </div>
    </div>
    <h4 style="margin:8px 0">Recent Attendance</h4>
    <div id="inspectorHistWrap" class="table-wrap"></div>
  `;
  renderDataTable(document.getElementById("inspectorHistWrap"), ["Date", "Time", "Mode", "Status"], histRows);
}

function populateEditStudentForm(studentId) {
  const s = state.students.find((x) => Number(x.student_id) === Number(studentId));
  if (!s) return;
  document.getElementById("editName").value = s.full_name || "";
  if (s.department_id) document.getElementById("editDept").value = String(s.department_id);
  document.getElementById("editYear").value = s.academic_year || "";
  document.getElementById("editSection").value = s.section || "";
  document.getElementById("editEmail").value = s.email || "";
  document.getElementById("editPhone").value = s.contact_number || "";
  document.getElementById("editConsent").checked = !!s.biometric_consent;
  document.getElementById("editActive").checked = !!s.is_active;
}

function stopEnrollCamera() {
  if (state.enrollStream) {
    state.enrollStream.getTracks().forEach((t) => t.stop());
    state.enrollStream = null;
  }
  const sBtn = document.getElementById("enrollStartCamBtn");
  const cBtn = document.getElementById("enrollCaptureBurstBtn");
  const xBtn = document.getElementById("enrollStopCamBtn");
  if (sBtn) sBtn.disabled = false;
  if (cBtn) cBtn.disabled = true;
  if (xBtn) xBtn.disabled = true;
}

// -------------------- 4. Attendance Page --------------------
async function loadAttendancePage() {
  try {
    const today = new Date().toISOString().slice(0, 10);
    const weekAgo = new Date(Date.now() - 7 * 86400000).toISOString().slice(0, 10);
    if (!document.getElementById("attFromDate").value) document.getElementById("attFromDate").value = weekAgo;
    if (!document.getElementById("attToDate").value) document.getElementById("attToDate").value = today;
    if (!document.getElementById("ovDate").value) document.getElementById("ovDate").value = today;
    if (!document.getElementById("finDate").value) document.getElementById("finDate").value = today;
    if (!document.getElementById("ovTime").value) document.getElementById("ovTime").value = new Date().toTimeString().slice(0, 8);

    const [students, sessions] = await Promise.all([api("/api/students?only_active=true"), api("/api/sessions")]);
    state.sessions = sessions;
    document.getElementById("ovStudent").innerHTML = students.map((s) => `<option value="${s.student_id}">${s.student_id} — ${escapeHtml(s.full_name)}</option>`).join("");
    const sessOpts = sessions.filter((s) => s.is_active).map((s) => `<option value="${s.session_id}">${escapeHtml(s.name)} (${s.end_time})</option>`).join("");
    document.getElementById("ovSession").innerHTML = sessOpts;
    document.getElementById("finSession").innerHTML = sessOpts;

    await refreshAttendanceLogs();
    const unknowns = await api("/api/attendance/unknown");
    renderDataTable(document.getElementById("unknownLogsWrap"), ["log_id", "detected_at", "best_score", "model_name", "note"], unknowns);
  } catch (err) {
    toast(err.message, "error");
  }
}

async function refreshAttendanceLogs() {
  const params = new URLSearchParams();
  const f = document.getElementById("attFromDate").value;
  const t = document.getElementById("attToDate").value;
  const d = document.getElementById("attDeptFilter").value;
  const m = document.getElementById("attModeFilter").value;
  const s = document.getElementById("attStatusFilter").value;
  if (f) params.set("start_date", f);
  if (t) params.set("end_date", t);
  if (d) params.set("department_id", d);
  if (m) params.set("mode", m);
  if (s) params.set("status", s);

  const rows = await api(`/api/attendance?${params.toString()}`);
  renderDataTable(
    document.getElementById("attTableWrap"),
    ["student_id", "full_name", "department_name", "date", "time", "mode", "status", "recognition_model"],
    rows
  );
}

// -------------------- 5. Reports Page --------------------
async function loadReportsPage() {
  const today = new Date().toISOString().slice(0, 10);
  const monthAgo = new Date(Date.now() - 30 * 86400000).toISOString().slice(0, 10);
  if (!document.getElementById("repStartDate").value) document.getElementById("repStartDate").value = monthAgo;
  if (!document.getElementById("repEndDate").value) document.getElementById("repEndDate").value = today;

  const [types, students, depts] = await Promise.all([
    api("/api/reports/types"),
    api("/api/students?only_active=false"),
    api("/api/departments"),
  ]);
  const rSel = document.getElementById("repTypeSelect");
  if (!rSel.options.length) rSel.innerHTML = types.map((t) => `<option>${escapeHtml(t)}</option>`).join("");
  document.getElementById("repDeptFilter").innerHTML = `<option value="">All Departments</option>` + depts.map((d) => `<option value="${d.dept_id}">${escapeHtml(d.name)}</option>`).join("");
  document.getElementById("repStuFilter").innerHTML = `<option value="">All Students</option>` + students.map((s) => `<option value="${s.student_id}">${s.student_id} — ${escapeHtml(s.full_name)}</option>`).join("");
  await generateReportPreview();
}

function reportQueryParams() {
  const p = new URLSearchParams({ report_type: document.getElementById("repTypeSelect").value });
  const sd = document.getElementById("repStartDate").value;
  const ed = document.getElementById("repEndDate").value;
  const d = document.getElementById("repDeptFilter").value;
  const s = document.getElementById("repStuFilter").value;
  if (sd) p.set("start_date", sd);
  if (ed) p.set("end_date", ed);
  if (d) p.set("department_id", d);
  if (s) p.set("student_id", s);
  return p;
}

async function generateReportPreview() {
  const data = await api(`/api/reports/preview?${reportQueryParams().toString()}`);
  document.getElementById("repSumInst").textContent = data.summary.institution_name;
  document.getElementById("repSumRows").textContent = String(data.summary.total_rows);
  document.getElementById("repSumPct").textContent =
    data.summary.attendance_percentage !== null ? `${data.summary.attendance_percentage}%` : "N/A";
  renderDataTable(document.getElementById("repTableWrap"), data.columns, data.rows);
}

// -------------------- 6. Settings Page --------------------
async function loadSettingsPage() {
  try {
    const [cfgData, sessions] = await Promise.all([api("/api/settings"), api("/api/sessions")]);
    const s = cfgData.settings;
    document.getElementById("cfgInstitution").value = s.institution_name || "";
    document.getElementById("cfgBackend").value = s.recognition_backend || "sface";
    document.getElementById("cfgSfaceThresh").value = s.sface_cosine_threshold || "0.36";
    document.getElementById("cfgLbphThresh").value = s.lbph_confidence_threshold || "65.0";
    document.getElementById("cfgLowPct").value = s.low_attendance_threshold || "75.0";
    document.getElementById("cfgSamplesNeeded").value = s.samples_needed || "12";
    document.getElementById("cfgLiveness").checked = s.liveness_enabled === "1";
    document.getElementById("cfgSaveUnknown").checked = s.save_unknown_snapshots === "1";

    renderDataTable(document.getElementById("sessionsTableWrap"), ["session_id", "name", "start_time", "late_cutoff_time", "end_time"], sessions);
    renderDataTable(document.getElementById("modelsTableWrap"), ["name", "available", "size_mb", "license"], cfgData.models);

    if (state.permissions.has("manage_backups")) {
      const backups = await api("/api/backups");
      renderDataTable(document.getElementById("backupsTableWrap"), ["filename", "size_kb", "created_at"], backups);
      document.getElementById("restoreSelect").innerHTML = backups.map((b) => `<option value="${escapeHtml(b.path)}">${escapeHtml(b.filename)}</option>`).join("");
    }
    if (state.permissions.has("view_audit_logs")) {
      const logs = await api("/api/audit-logs?limit=100");
      renderDataTable(document.getElementById("auditLogsWrap"), ["timestamp", "username", "action", "target_type", "details"], logs);
    }
  } catch (err) {
    toast(err.message, "error");
  }
}

// -------------------- Wire All Event Listeners --------------------
document.addEventListener("DOMContentLoaded", async () => {
  initHoloCanvas("loginHoloCanvas", () => state.holoSecondaryMode);
  initHoloCanvas("recHoloCanvas", () => state.holoMode);

  // Check active session
  try {
    const me = await api("/api/auth/me");
    document.getElementById("loginInstName").textContent = me.institution_name || "Smart Attendance";
    showApp(me);
  } catch (_) {
    try {
      const h = await fetch("/api/health").then((r) => r.json());
      if (h.institution_name) document.getElementById("loginInstName").textContent = h.institution_name;
    } catch (_) {}
    showLogin();
  }

  // Login / Logout
  document.getElementById("loginForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const errBox = document.getElementById("loginError");
    errBox.classList.add("hidden");
    try {
      const data = await api("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          username: document.getElementById("loginUsername").value,
          password: document.getElementById("loginPassword").value,
        }),
      });
      toast(`Signed in as ${data.user.username}`, "success");
      showApp(data);
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
    }
  });

  document.getElementById("logoutBtn").addEventListener("click", async () => {
    await api("/api/auth/logout", { method: "POST" });
    showLogin();
  });

  // Sidebar & Mobile Drawer
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => navigateTo(btn.dataset.page));
  });
  document.getElementById("openSidebarBtn").addEventListener("click", () => document.getElementById("sidebar").classList.add("open"));
  document.getElementById("closeSidebarBtn").addEventListener("click", () => document.getElementById("sidebar").classList.remove("open"));
  document.getElementById("refreshPageBtn").addEventListener("click", () => navigateTo(state.currentPage));
  document.getElementById("jumpAttendanceBtn").addEventListener("click", () => navigateTo("attendance"));

  // Global search jump
  document.getElementById("globalSearchInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      document.getElementById("stuSearchInput").value = e.target.value;
      navigateTo("students");
    }
  });

  // Notifications drawer
  document.getElementById("notifToggleBtn").addEventListener("click", () => {
    document.getElementById("notifDrawer").classList.toggle("hidden");
  });
  document.getElementById("clearNotifBtn").addEventListener("click", () => {
    state.notifications = [];
    renderNotifications();
  });

  // Dashboard Trend Switcher
  document.querySelectorAll("#trendRangeTabs .seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#trendRangeTabs .seg-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.trendRange = b.dataset.range;
      renderFlowChart();
    });
  });

  // Recognition Controls
  document.getElementById("startCamBtn").addEventListener("click", startRecognitionCamera);
  document.getElementById("stopCamBtn").addEventListener("click", stopRecognitionCamera);
  document.getElementById("trainModelsBtn").addEventListener("click", async () => {
    const box = document.getElementById("trainReportBox");
    box.textContent = "Training & syncing profile photos...";
    try {
      const rep = await api("/api/recognition/train", { method: "POST" });
      const acc = rep.evaluation.holdout_accuracy_pct;
      box.textContent = `Trained ${rep.students_trained} student(s), ${rep.sface_embeddings} SFace embeddings (synced ${rep.synced_profiles} profile photos). ${acc !== null ? "Holdout Accuracy: " + acc + "%" : rep.evaluation.note}`;
      toast("Model training & sync complete.", "success");
      loadRecognitionPage();
    } catch (err) {
      box.textContent = err.message;
      toast(err.message, "error");
    }
  });

  document.getElementById("recPhotoTestBtn").addEventListener("click", async () => {
    const file = document.getElementById("recPhotoUpload").files[0];
    if (!file) return toast("Select an image first.", "warning");
    const reader = new FileReader();
    reader.onload = async () => {
      try {
        const mode = document.querySelector('input[name="recMode"]:checked')?.value || "Entry";
        const sessionId = Number(document.getElementById("recSessionSelect").value) || null;
        const resp = await api("/api/recognition/frame", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            image_base64: reader.result,
            mode,
            session_id: sessionId,
            require_liveness: false,
            liveness_verified: true,
          }),
        });
        const img = new Image();
        img.onload = () => {
          const canvas = document.getElementById("recOverlayCanvas");
          canvas.width = img.width;
          canvas.height = img.height;
          const ctx = canvas.getContext("2d");
          ctx.drawImage(img, 0, 0);
          drawDetectionsOverlay(ctx, resp.detections);
          document.getElementById("camStandbyOverlay").classList.add("hidden");
        };
        img.src = reader.result;
        updateRecognitionUI(resp);
      } catch (err) {
        toast(err.message, "error");
      }
    };
    reader.readAsDataURL(file);
  });

  // Sub-tabs helper
  function bindSubTabs(groupSel, attr, panelPrefix) {
    document.querySelectorAll(`${groupSel} .seg-btn`).forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll(`${groupSel} .seg-btn`).forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        const target = b.dataset[attr];
        document.querySelectorAll(`[id^="${panelPrefix}-"]`).forEach((p) => p.classList.toggle("active", p.id === `${panelPrefix}-${target}`));
      });
    });
  }
  bindSubTabs("#studentSubTabs", "stab", "stab");
  bindSubTabs("#attSubTabs", "atab", "atab");
  bindSubTabs("#settingsSubTabs", "cfgtab", "cfgtab");

  // Student Events
  document.getElementById("stuSearchInput").addEventListener("input", refreshStudentTable);
  document.getElementById("stuDeptFilter").addEventListener("change", refreshStudentTable);
  document.getElementById("stuActiveOnly").addEventListener("change", refreshStudentTable);
  document.getElementById("manageStudentSelect").addEventListener("change", (e) => populateEditStudentForm(e.target.value));

  document.getElementById("registerStudentForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fd = new FormData();
    fd.append("student_id", document.getElementById("regSid").value);
    fd.append("full_name", document.getElementById("regName").value);
    fd.append("department_id", document.getElementById("regDept").value);
    fd.append("academic_year", document.getElementById("regYear").value);
    fd.append("section", document.getElementById("regSection").value);
    fd.append("email", document.getElementById("regEmail").value);
    fd.append("contact_number", document.getElementById("regPhone").value);
    fd.append("enrollment_date", document.getElementById("regEnrollDate").value);
    fd.append("biometric_consent", String(document.getElementById("regConsent").checked));
    const f = document.getElementById("regPhotoFile").files[0];
    if (f) fd.append("profile_photo", f);
    try {
      const res = await api("/api/students", { method: "POST", body: fd });
      toast(res.message, "success");
      e.target.reset();
      await refreshStudentTable();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("editStudentForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const sid = document.getElementById("manageStudentSelect").value;
    const fd = new FormData();
    fd.append("full_name", document.getElementById("editName").value);
    fd.append("department_id", document.getElementById("editDept").value);
    fd.append("academic_year", document.getElementById("editYear").value);
    fd.append("section", document.getElementById("editSection").value);
    fd.append("email", document.getElementById("editEmail").value);
    fd.append("contact_number", document.getElementById("editPhone").value);
    fd.append("biometric_consent", String(document.getElementById("editConsent").checked));
    fd.append("is_active", String(document.getElementById("editActive").checked));
    const f = document.getElementById("editPhotoFile").files[0];
    if (f) fd.append("profile_photo", f);
    try {
      const res = await api(`/api/students/${sid}`, { method: "PUT", body: fd });
      toast(res.message, "success");
      await refreshStudentTable();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("purgeBiometricsBtn").addEventListener("click", async () => {
    const sid = document.getElementById("manageStudentSelect").value;
    if (!confirm(`Delete biometric face data only for student #${sid}?`)) return;
    try {
      const res = await api(`/api/students/${sid}/biometrics`, { method: "DELETE" });
      toast(res.message, "warning");
      await refreshStudentTable();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("deleteStudentBtn").addEventListener("click", async () => {
    const sid = document.getElementById("manageStudentSelect").value;
    if (!confirm(`Permanently delete student #${sid} and all attendance/biometric records?`)) return;
    try {
      const res = await api(`/api/students/${sid}`, { method: "DELETE" });
      toast(res.message, "warning");
      await refreshStudentTable();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  // Webcam & Upload Enrollment
  document.getElementById("enrollStartCamBtn").addEventListener("click", async () => {
    try {
      state.enrollStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
      const v = document.getElementById("enrollVideo");
      v.srcObject = state.enrollStream;
      await v.play();
      document.getElementById("enrollStartCamBtn").disabled = true;
      document.getElementById("enrollCaptureBurstBtn").disabled = false;
      document.getElementById("enrollStopCamBtn").disabled = false;
    } catch (err) {
      toast("Camera error: " + err.message, "error");
    }
  });

  document.getElementById("enrollStopCamBtn").addEventListener("click", stopEnrollCamera);

  document.getElementById("enrollCaptureBurstBtn").addEventListener("click", async () => {
    const sid = document.getElementById("enrollStudentSelect").value;
    const v = document.getElementById("enrollVideo");
    const status = document.getElementById("enrollLiveStatus");
    const c = document.createElement("canvas");
    c.width = v.videoWidth || 640;
    c.height = v.videoHeight || 480;
    const ctx = c.getContext("2d");
    const frames = [];
    for (let i = 0; i < 8; i++) {
      status.textContent = `Capturing sample ${i + 1}/8...`;
      ctx.drawImage(v, 0, 0, c.width, c.height);
      frames.push(c.toDataURL("image/jpeg", 0.9));
      await new Promise((r) => setTimeout(r, 220));
    }
    try {
      status.textContent = "Validating quality & training SFace embeddings...";
      const res = await api(`/api/students/${sid}/enroll`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ images_base64: frames, replace_existing: document.getElementById("enrollReplaceExisting").checked }),
      });
      status.textContent = `Saved ${res.saved} samples (rejected ${res.rejected}). Recognizer updated!`;
      toast(`Enrolled ${res.saved} samples for student #${sid}`, "success");
      await refreshStudentTable();
    } catch (err) {
      status.textContent = err.message;
      toast(err.message, "error");
    }
  });

  document.getElementById("enrollUploadBtn").addEventListener("click", async () => {
    const sid = document.getElementById("enrollStudentSelect").value;
    const files = Array.from(document.getElementById("enrollMultiFiles").files || []);
    if (!files.length) return toast("Select at least one face photo.", "warning");
    const readAll = files.map(
      (f) =>
        new Promise((resolve) => {
          const r = new FileReader();
          r.onload = () => resolve(r.result);
          r.readAsDataURL(f);
        })
    );
    const b64List = await Promise.all(readAll);
    const box = document.getElementById("enrollUploadResult");
    try {
      const res = await api(`/api/students/${sid}/enroll`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ images_base64: b64List, replace_existing: document.getElementById("enrollReplaceExisting").checked }),
      });
      box.textContent = `Saved ${res.saved} sample(s), rejected ${res.rejected}. Recognizer updated.`;
      toast(`Enrolled ${res.saved} uploaded photo(s).`, "success");
      await refreshStudentTable();
    } catch (err) {
      box.textContent = err.message;
      toast(err.message, "error");
    }
  });

  // Attendance Events
  document.getElementById("attFilterBtn").addEventListener("click", refreshAttendanceLogs);
  document.getElementById("overrideForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const res = await api("/api/attendance/override", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          student_id: Number(document.getElementById("ovStudent").value),
          session_id: Number(document.getElementById("ovSession").value) || null,
          date_str: document.getElementById("ovDate").value,
          time_str: document.getElementById("ovTime").value,
          mode: document.getElementById("ovMode").value,
          status: document.getElementById("ovStatus").value,
          reason: document.getElementById("ovReason").value,
        }),
      });
      toast(res.message, "success");
      await refreshAttendanceLogs();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("finalizeBtn").addEventListener("click", async () => {
    try {
      const res = await api("/api/attendance/finalize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          target_date: document.getElementById("finDate").value,
          session_id: Number(document.getElementById("finSession").value) || null,
        }),
      });
      toast(res.message, "info");
      await refreshAttendanceLogs();
    } catch (err) {
      toast(err.message, "warning");
    }
  });

  // Reports & Exports
  document.getElementById("repGenerateBtn").addEventListener("click", generateReportPreview);
  document.getElementById("repTypeSelect").addEventListener("change", generateReportPreview);
  ["csv", "xlsx", "pdf"].forEach((fmt) => {
    document.getElementById(`export${fmt[0].toUpperCase() + fmt.slice(1)}Btn`).addEventListener("click", () => {
      const p = reportQueryParams();
      p.set("format", fmt);
      window.location.href = `/api/reports/export?${p.toString()}`;
      toast(`Downloading ${fmt.toUpperCase()} report...`, "success");
    });
  });

  // Settings Events
  document.getElementById("settingsForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const res = await api("/api/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          institution_name: document.getElementById("cfgInstitution").value,
          recognition_backend: document.getElementById("cfgBackend").value,
          sface_cosine_threshold: document.getElementById("cfgSfaceThresh").value,
          lbph_confidence_threshold: document.getElementById("cfgLbphThresh").value,
          low_attendance_threshold: document.getElementById("cfgLowPct").value,
          samples_needed: document.getElementById("cfgSamplesNeeded").value,
          liveness_enabled: document.getElementById("cfgLiveness").checked ? "1" : "0",
          save_unknown_snapshots: document.getElementById("cfgSaveUnknown").checked ? "1" : "0",
        }),
      });
      toast(res.message, "success");
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("sessionForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const res = await api("/api/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: document.getElementById("sessName").value,
          start_time: document.getElementById("sessStart").value,
          late_cutoff_time: document.getElementById("sessLate").value,
          end_time: document.getElementById("sessEnd").value,
          require_entry_before_exit: document.getElementById("sessReqEntry").checked,
        }),
      });
      toast(res.message, "success");
      loadSettingsPage();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("deptForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const res = await api("/api/departments", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          code: document.getElementById("deptCode").value,
          name: document.getElementById("deptName").value,
        }),
      });
      toast(res.message, "success");
      e.target.reset();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("downloadModelsBtn").addEventListener("click", async () => {
    try {
      await api("/api/models/download", { method: "POST" });
      toast("Models verified/downloaded.", "success");
      loadSettingsPage();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("createBackupBtn").addEventListener("click", async () => {
    try {
      const res = await api("/api/backups", { method: "POST" });
      toast(res.message, "success");
      loadSettingsPage();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("restoreBackupBtn").addEventListener("click", async () => {
    const path = document.getElementById("restoreSelect").value;
    if (!path || !confirm("Restore selected database backup? A pre-restore safety snapshot will be created.")) return;
    try {
      const res = await api("/api/backups/restore", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ backup_path: path }),
      });
      toast(res.message, "warning");
      loadSettingsPage();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("changePwForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const res = await api("/api/auth/change-password", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          current_password: document.getElementById("curPw").value,
          new_password: document.getElementById("newPw").value,
        }),
      });
      toast(res.message, "success");
      e.target.reset();
    } catch (err) {
      toast(err.message, "error");
    }
  });

  document.getElementById("createAdminForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const res = await api("/api/admins", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          username: document.getElementById("newAdminUser").value,
          full_name: document.getElementById("newAdminName").value,
          role: document.getElementById("newAdminRole").value,
          password: document.getElementById("newAdminPw").value,
        }),
      });
      toast(res.message, "success");
      e.target.reset();
    } catch (err) {
      toast(err.message, "error");
    }
  });
});
