"use strict";
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const today = () => new Date().toLocaleDateString("en-CA"); // YYYY-MM-DD in local time

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children) node.append(c ?? "");
  return node;
}

async function api(path, opts = {}) {
  if (opts.json !== undefined) {
    opts.body = JSON.stringify(opts.json);
    opts.headers = { "Content-Type": "application/json" };
  }
  const res = await fetch(path, opts);
  if (res.status === 204) return null;
  let data = null;
  try { data = await res.json(); } catch { /* non-JSON body */ }
  if (!res.ok) {
    let msg = data?.detail ?? `Request failed (${res.status})`;
    if (Array.isArray(msg)) msg = msg.map((m) => `${m.loc?.at(-1) ?? ""}: ${m.msg}`).join("; ");
    const err = new Error(msg);
    err.status = res.status;
    throw err;
  }
  return data;
}

function toast(text, kind = "in") {
  const t = el("div", { class: `toast ${kind}` }, text);
  $("#toasts").append(t);
  setTimeout(() => t.remove(), 6000);
}

/* ── tabs ─────────────────────────────────────────────────────────────── */
let currentTab = "live";
const loaders = { live: loadLive, people: loadPeople, records: loadRecords, assistant: loadNim, settings: loadSettings };

function showTab(name) {
  currentTab = name;
  for (const b of $$(".tabs button")) b.setAttribute("aria-selected", String(b.dataset.tab === name));
  for (const p of $$(".panel")) p.hidden = p.id !== `tab-${name}`;
  // Only hold the video stream open while it is visible.
  if (name === "live") $("#video").src = "/video"; else $("#video").removeAttribute("src");
  loaders[name]?.();
}
for (const b of $$(".tabs button")) b.addEventListener("click", () => showTab(b.dataset.tab));

// Reconnect a video stream that dropped (e.g. the app was restarted).
for (const id of ["#video", "#enroll-video"]) {
  const img = $(id);
  const retry = () => setTimeout(() => {
    if (img.getAttribute("src")) img.src = `/video?t=${Date.now()}`;
  }, 2000);
  img.addEventListener("error", retry);
  img.addEventListener("abort", retry);
}
for (const b of $$("[data-close]")) b.addEventListener("click", () => b.closest("dialog").close());

/* ── live ─────────────────────────────────────────────────────────────── */
let lastNotice = 0;
let firstStatus = true;

async function pollStatus() {
  try {
    const s = await api(`/api/status?after=${lastNotice}`);
    $("#pill-cam").className = `pill ${s.camera_ok ? "on" : "off"}`;
    $("#pill-cam").textContent = s.camera_ok ? `Camera ${s.camera_index}` : "Camera offline";
    $("#pill-nim").className = `pill ${s.nim_configured ? "on" : "off"}`;
    $("#pill-nim").textContent = s.nim_configured ? (s.liveness_on ? "NIM liveness on" : "NIM connected") : "NIM key missing";
    $("#clock").textContent = s.now.slice(11);
    $("#fps").textContent = `${s.fps} fps`;
    const names = s.in_view.map((f) => f.name);
    $("#in-view").textContent = names.length ? `In view: ${names.join(", ")}` : "Nobody in view";
    for (const n of s.notices) {
      lastNotice = Math.max(lastNotice, n.id);
      if (!firstStatus) toast(n.text, n.kind);
    }
    if (s.notices.length && !firstStatus && currentTab === "live") loadLive();
    firstStatus = false;
  } catch {
    $("#pill-cam").className = "pill off";
    $("#pill-cam").textContent = "App not responding";
  }
}

async function loadLive() {
  const [att, events] = await Promise.all([api("/api/attendance"), api("/api/events?limit=25")]);
  $("#s-present").textContent = att.counts.present;
  $("#s-late").textContent = att.counts.late;
  $("#s-absent").textContent = att.counts.absent;
  $("#s-total").textContent = att.total;

  const here = att.roster.filter((r) => r.check_in).sort((a, b) => b.check_in.localeCompare(a.check_in));
  $("#today-list").replaceChildren(...(here.length
    ? here.map((r) => el("div", { class: "item" },
        el("span", {}, r.name, " ", el("span", { class: `badge ${r.status}` }, r.status)),
        el("small", {}, `${r.check_in.slice(0, 5)}${r.check_out ? " → " + r.check_out.slice(0, 5) : ""}`)))
    : [el("p", { class: "muted" }, "No one has checked in yet.")]));

  const labels = { check_in: "Checked in", check_out: "Checked out", spoof_blocked: "Spoof blocked",
    unknown: "Unknown face", enrolled: "Face enrolled", manual_edit: "Manual edit", liveness_error: "Liveness unavailable" };
  $("#events").replaceChildren(...(events.length
    ? events.map((e) => el("div", { class: "item" },
        el("span", {}, `${labels[e.kind] ?? e.kind}${e.name ? ": " + e.name : ""}`,
          e.detail ? el("small", {}, `  ${e.detail}`) : ""),
        el("small", {}, e.ts.slice(5, 16).replace("T", " "))))
    : [el("p", { class: "muted" }, "Nothing yet.")]));
}

/* ── people ───────────────────────────────────────────────────────────── */
let people = [];
let editingPerson = null;

async function loadPeople() {
  people = await api("/api/people");
  renderPeople();
}

function renderPeople() {
  const q = $("#people-search").value.trim().toLowerCase();
  const rows = people.filter((p) => !q || `${p.name} ${p.code} ${p.department}`.toLowerCase().includes(q));
  $("#people-empty").hidden = people.length > 0;
  $("#people-body").replaceChildren(...rows.map((p) => el("tr", {},
    el("td", {}, p.samples
      ? el("img", { class: "avatar", src: `/api/people/${p.id}/photo?v=${p.samples}`, alt: "" })
      : el("span", { class: "avatar" })),
    el("td", {}, p.name),
    el("td", {}, p.code),
    el("td", {}, p.department),
    el("td", {}, p.role),
    el("td", {}, p.samples ? String(p.samples) : el("span", { class: "warn-text" }, "Not enrolled")),
    el("td", {}, el("input", { type: "checkbox", checked: !!p.active, "aria-label": `Active: ${p.name}`,
      onchange: (e) => api(`/api/people/${p.id}`, { method: "PATCH", json: { active: e.target.checked } })
        .then(loadPeople).catch((err) => toast(err.message, "error")) })),
    el("td", { class: "actions" },
      el("button", { class: "link", onclick: () => openEnroll(p) }, p.samples ? "Re-enrol" : "Enrol face"),
      el("button", { class: "link", onclick: () => openPerson(p) }, "Edit"),
      el("button", { class: "link danger", onclick: () => deletePerson(p) }, "Delete")),
  )));
}
$("#people-search").addEventListener("input", renderPeople);
$("#btn-add-person").addEventListener("click", () => openPerson(null));

function openPerson(p) {
  editingPerson = p;
  const f = $("#person-form");
  f.reset();
  $("#person-title").textContent = p ? "Edit person" : "Add person";
  $("#person-error").textContent = "";
  if (p) for (const k of ["name", "code", "department", "role"]) f.elements[k].value = p[k];
  $("#dlg-person").showModal();
}

$("#person-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const body = Object.fromEntries(new FormData(e.target));
  try {
    const saved = editingPerson
      ? await api(`/api/people/${editingPerson.id}`, { method: "PATCH", json: body })
      : await api("/api/people", { method: "POST", json: body });
    $("#dlg-person").close();
    await loadPeople();
    if (!editingPerson) openEnroll(saved);
  } catch (err) {
    $("#person-error").textContent = err.message;
  }
});

async function deletePerson(p) {
  if (!confirm(`Delete ${p.name} and all of their attendance records? This cannot be undone.`)) return;
  try { await api(`/api/people/${p.id}`, { method: "DELETE" }); loadPeople(); }
  catch (err) { toast(err.message, "error"); }
}

/* ── enrolment ────────────────────────────────────────────────────────── */
let enrolling = null;

function openEnroll(p) {
  enrolling = p;
  $("#enroll-name").textContent = p.name;
  $("#enroll-error").textContent = "";
  $("#enroll-ok").textContent = "";
  $("#enroll-replace").checked = false;
  $("#enroll-video").src = "/video";
  $("#dlg-enroll").showModal();
}
$("#dlg-enroll").addEventListener("close", () => { $("#enroll-video").removeAttribute("src"); loadPeople(); });

async function enroll(makeRequest) {
  const btn = $("#btn-capture");
  $("#enroll-error").textContent = "";
  $("#enroll-ok").textContent = "";
  btn.disabled = true;
  btn.textContent = "Capturing… hold still";
  const params = new URLSearchParams({ replace: $("#enroll-replace").checked });
  try {
    let res;
    try {
      res = await makeRequest(params);
    } catch (err) {
      if (err.status !== 409 || !confirm(`${err.message}\n\nEnrol anyway?`)) throw err;
      params.set("force", "true");
      res = await makeRequest(params);
    }
    $("#enroll-ok").textContent = `Saved ${res.samples_added} sample(s). ${enrolling.name} can now be recognised.`;
  } catch (err) {
    $("#enroll-error").textContent = err.message;
  } finally {
    btn.disabled = false;
    btn.textContent = "Capture from camera";
  }
}
$("#btn-capture").addEventListener("click", () =>
  enroll((params) => api(`/api/people/${enrolling.id}/enroll?${params}`, { method: "POST" })));
$("#enroll-file").addEventListener("change", (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  enroll((params) => {
    const body = new FormData();
    body.append("file", file);
    return api(`/api/people/${enrolling.id}/enroll-photo?${params}`, { method: "POST", body });
  });
});

/* ── records ──────────────────────────────────────────────────────────── */
let editingRecord = null;

async function loadRecords() {
  const day = $("#rec-day").value || today();
  const [att, stats] = await Promise.all([api(`/api/attendance?day=${day}`), api("/api/stats?days=14")]);
  $("#rec-empty").hidden = att.roster.length > 0;
  $("#rec-body").replaceChildren(...att.roster.map((r) => el("tr", {},
    el("td", {}, r.name),
    el("td", {}, r.code),
    el("td", {}, r.department),
    el("td", {}, el("span", { class: `badge ${r.status}` }, r.status)),
    el("td", {}, r.check_in?.slice(0, 5) ?? "–"),
    el("td", {}, r.check_out?.slice(0, 5) ?? "–"),
    el("td", {}, r.hours != null ? r.hours.toFixed(2) : "–"),
    el("td", {}, r.confidence != null ? `${Math.round(r.confidence * 100)}%` : r.source === "manual" ? "manual" : "–"),
    el("td", { class: "wrap" }, [r.liveness, r.note].filter(Boolean).join(" · ")),
    el("td", { class: "actions" }, el("button", { class: "link", onclick: () => openRecord(r, day) }, "Edit")),
  )));

  const max = Math.max(1, ...stats.map((s) => s.present + s.late + s.absent));
  $("#chart").replaceChildren(...stats.map((s) => el("div", { class: "col", title: `${s.day}: ${s.present} present, ${s.late} late, ${s.absent} absent` },
    el("div", { class: "stack" },
      ...["present", "late", "absent"].filter((k) => s[k] > 0)
        .map((k) => el("div", { class: `seg ${k}`, style: `height:${(s[k] / max) * 100}%` }))),
    el("span", { class: "day" }, s.day.slice(8)))));
}
$("#rec-day").addEventListener("change", loadRecords);
$("#btn-export").addEventListener("click", () => {
  const params = new URLSearchParams({ start: $("#exp-start").value, end: $("#exp-end").value });
  location.href = `/api/export.csv?${params}`;
});

function openRecord(r, day) {
  editingRecord = { ...r, day };
  const f = $("#record-form");
  f.reset();
  $("#record-name").textContent = `${r.name}, ${day}`;
  $("#record-error").textContent = "";
  f.elements.status.value = r.status === "absent" ? "present" : r.status;
  f.elements.check_in.value = r.check_in?.slice(0, 5) ?? "";
  f.elements.check_out.value = r.check_out?.slice(0, 5) ?? "";
  f.elements.note.value = r.note ?? "";
  $("#record-delete").hidden = !r.record_id;
  $("#dlg-record").showModal();
}
$("#record-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = Object.fromEntries(new FormData(e.target));
  try {
    await api("/api/attendance/manual", { method: "POST", json: {
      person_id: editingRecord.person_id, day: editingRecord.day, status: f.status,
      check_in: f.check_in || null, check_out: f.check_out || null, note: f.note } });
    $("#dlg-record").close();
    loadRecords();
  } catch (err) { $("#record-error").textContent = err.message; }
});
$("#record-delete").addEventListener("click", async () => {
  if (!confirm("Clear this record? The person will show as absent for the day.")) return;
  await api(`/api/attendance/${editingRecord.record_id}`, { method: "DELETE" });
  $("#dlg-record").close();
  loadRecords();
});

/* ── assistant & NIM ──────────────────────────────────────────────────── */
async function loadNim(force = false) {
  const s = await api(`/api/nim/status${force ? "?force=true" : ""}`);
  const yes = (v) => (v === null ? "not checked" : v ? "available" : "NOT in your model list");
  $("#nim-line").textContent = !s.configured ? "API key missing: add it to .env and restart"
    : s.reachable ? `Connected · ${s.chat_model}` : `Not reachable: ${s.error}`;
  $("#nim-detail").replaceChildren(
    el("dt", {}, "API key"), el("dd", {}, s.configured ? "set" : "missing"),
    el("dt", {}, "Connection"), el("dd", {}, s.reachable ? "OK" : s.error || "not tested"),
    el("dt", {}, "Vision model"), el("dd", {}, `${s.vision_model} (${yes(s.vision_model_listed)})`),
    el("dt", {}, "Chat model"), el("dd", {}, `${s.chat_model} (${yes(s.chat_model_listed)})`));
}
$("#btn-nim-test").addEventListener("click", () => loadNim(true));

async function ask(question) {
  const chat = $("#chat");
  const btn = $("#ask-btn");
  chat.prepend(el("div", { class: "msg q" }, question));
  const pending = el("div", { class: "msg a muted" }, "Thinking…");
  chat.prepend(pending);
  btn.disabled = true;
  try {
    const res = await api("/api/assistant", { method: "POST", json: { question } });
    pending.className = "msg a";
    pending.textContent = res.answer;
  } catch (err) {
    pending.className = "msg a err";
    pending.textContent = err.message;
  } finally { btn.disabled = false; }
}
$("#ask-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("#ask-input").value.trim();
  if (q) { ask(q); $("#ask-input").value = ""; }
});
for (const b of $$("#chips button")) b.addEventListener("click", () => ask(b.textContent));

/* ── settings ─────────────────────────────────────────────────────────── */
async function loadSettings() {
  const s = await api("/api/settings");
  const f = $("#settings-form");
  for (const k of ["work_start", "late_after", "checkout_gap_min", "match_threshold", "confirm_frames"]) f.elements[k].value = s[k];
  f.elements.liveness_enabled.checked = s.liveness_enabled === "1";
  f.elements.liveness_fail_open.checked = s.liveness_fail_open === "1";
  loadNim();
  loadCameras();
}
$("#settings-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = e.target.elements;
  try {
    await api("/api/settings", { method: "PUT", json: {
      work_start: f.work_start.value, late_after: f.late_after.value,
      checkout_gap_min: Number(f.checkout_gap_min.value), match_threshold: Number(f.match_threshold.value),
      confirm_frames: Number(f.confirm_frames.value),
      liveness_enabled: f.liveness_enabled.checked, liveness_fail_open: f.liveness_fail_open.checked } });
    $("#settings-msg").textContent = "Saved.";
  } catch (err) { $("#settings-msg").textContent = err.message; }
  setTimeout(() => { $("#settings-msg").textContent = ""; }, 4000);
});

async function loadCameras() {
  const sel = $("#camera-select");
  try {
    const cams = await api("/api/cameras");
    sel.replaceChildren(...(cams.length
      ? cams.map((c) => el("option", { value: c.index, selected: c.active }, `${c.index}: ${c.name}${c.active ? " (in use)" : ""}`))
      : [el("option", { value: "" }, "No cameras found")]));
  } catch (err) { $("#camera-msg").textContent = err.message; }
}
$("#btn-rescan").addEventListener("click", loadCameras);
$("#btn-camera").addEventListener("click", async () => {
  const index = Number($("#camera-select").value);
  const res = await api("/api/camera", { method: "POST", json: { index } });
  $("#camera-msg").textContent = res.ok ? `Now using camera ${index}.` : `Camera ${index} could not be opened.`;
  loadCameras();
});

/* ── start ────────────────────────────────────────────────────────────── */
$("#rec-day").value = today();
$("#exp-end").value = today();
$("#exp-start").value = new Date(Date.now() - 29 * 864e5).toLocaleDateString("en-CA");
showTab("live");
pollStatus();
setInterval(pollStatus, 1000);
setInterval(() => { if (currentTab === "live") loadLive().catch(() => {}); }, 10000);
