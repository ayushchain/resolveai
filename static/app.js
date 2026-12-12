"use strict";
let currentIssue = null;
let suggestions = [];

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g,
  (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const role = () => $("role").value;
const user = () => role() + "-user";

async function api(path, body) {
  const opts = body ? {method: "POST", headers: {"Content-Type": "application/json"},
                       body: JSON.stringify(body)} : {};
  const res = await fetch(path, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
  return data;
}

function render(state) {
  if (!state || !state.issue) return;
  currentIssue = state.issue.id;
  const issue = state.issue;

  $("chat").innerHTML = state.messages.map((m) =>
    `<div class="msg ${m.role === "agent" ? "agent" : "user"}">
       <span class="who">${esc(m.sender)} · ${esc(m.role)}</span>${esc(m.text)}</div>`
  ).join("");
  $("chat").scrollTop = $("chat").scrollHeight;

  $("suggestions").innerHTML = suggestions.map((s, i) =>
    `<button data-s="${i}">${esc(s)}</button>`).join("");
  document.querySelectorAll("#suggestions button").forEach((b) =>
    b.onclick = () => send(suggestions[Number(b.dataset.s)]));

  const last = state.classifications[state.classifications.length - 1];
  $("classification").innerHTML = last ? `
    <div class="card">
      <h3>${esc(last.class)} <small>confidence ${esc(last.confidence)}</small></h3>
      <div class="conf-bar"><div class="conf-fill" style="width:${Math.round(last.confidence*100)}%"></div></div>
      <p>${esc(last.explanation)}</p>
      <p><small>Status: <b>${esc(issue.status)}</b> · Slots known:
        ${esc(Object.keys(issue.slots || {}).join(", ") || "none")}</small></p>
      ${state.classifications.length > 1 ? `<p><small>History: ${
        state.classifications.map(c => esc(c.class)).join(" → ")}</small></p>` : ""}
    </div>` : "<p class='muted'>Not classified yet.</p>";

  const timelineArt = state.artifacts.find(a => a.kind === "investigation");
  let timelineHtml = "";
  if (timelineArt) {
    try {
      const steps = JSON.parse(timelineArt.body);
      timelineHtml += steps.map(s =>
        `<div class="card"><h3>${esc(s.step)}</h3><p>${esc(s.detail)}</p></div>`).join("");
    } catch (e) { /* ignore */ }
  }
  timelineHtml += state.artifacts.filter(a => a.kind !== "investigation").map(a =>
    `<div class="card"><h3>${esc(a.title)} <small>[${esc(a.kind)} · ${esc(a.status)}]</small></h3>
     <pre>${esc(a.body)}</pre></div>`).join("");
  $("timeline").innerHTML = timelineHtml ||
    "<p class='muted'>Evidence, hypotheses, PRs and escalations appear here.</p>";

  let prdHtml = state.conflicts.map(c =>
    `<div class="card conflict"><h3>⚠️ Conflict: ${esc(c.attribute)}</h3>
     ${c.requirements.map(r => `<p><b>${esc(r.stakeholder)}</b> wants
       <b>${esc(r.value)}</b> — “${esc(r.statement)}”</p>`).join("")}
     <p><small>Approval blocked until a stakeholder resolves this explicitly.</small></p>
     ${c.values.map(v => `<button onclick="resolveConflict('${esc(c.attribute)}','${esc(v)}')">
       Choose ${esc(v)}</button>`).join(" ")}
     <button onclick="resolveConflict('${esc(c.attribute)}','both')">Support both</button>
     </div>`).join("");
  prdHtml += state.prds.map(p =>
    `<div class="card"><h3>PRD v${esc(p.version)} <small>[${esc(p.status)}]</small></h3>
     <pre>${esc(p.body)}</pre></div>`).join("");
  prdHtml += state.tickets.map(t =>
    `<div class="card"><h3>Ticket #${esc(t.id)}: ${esc(t.title)}</h3>
     <p>${esc(t.description)}</p>
     <p><small>Status ${esc(t.status)} · owner role ${esc(t.assignee_role)}
       ${t.blockers ? "· blockers: " + esc(t.blockers) : ""}</small></p></div>`).join("");
  $("prd").innerHTML = prdHtml ||
    "<p class='muted'>PRD versions, conflicts and engineering tickets appear here.</p>";

  $("followups").innerHTML = state.followups.length ? state.followups.map(f =>
    `<div class="card"><p><b>${esc(f.kind)}</b> → ${esc(f.target)}
     <small>[${esc(f.status)}]</small></p><p>${esc(f.message)}</p></div>`).join("")
    : "<p class='muted'>No follow-ups yet.</p>";

  $("audit").innerHTML = state.audit.map(a =>
    `<div class="card"><p><b>${esc(a.action)}</b> <small>by ${esc(a.actor)}</small></p>
     <p>${esc(a.detail)}</p>${a.reasoning ? `<p><small>${esc(a.reasoning)}</small></p>` : ""}
     <p><small>hash ${esc(String(a.hash).slice(0, 12))}…</small></p></div>`).join("")
    || "<p class='muted'>No audit entries yet.</p>";

  renderActions(state);
  refreshIssuesBar();
}

function renderActions(state) {
  const status = state.issue.status;
  const buttons = [];
  if (status === "awaiting_prd_approval")
    buttons.push(`<button onclick="doAction('approve_prd')">Approve PRD (stakeholder)</button>`);
  if (status === "awaiting_pr_approval")
    buttons.push(`<button onclick="doAction('approve_pr')">Approve PR / fix (engineer)</button>`);
  if (status === "awaiting_validation") {
    buttons.push(`<button onclick="doAction('validate_resolution',{ok:true})">Validate: fixed ✓</button>`);
    buttons.push(`<button class="warn" onclick="doAction('validate_resolution',{ok:false})">Not fixed — reopen</button>`);
  }
  $("actions").innerHTML = buttons.join("");
}

async function refreshIssuesBar() {
  const data = await api("/api/issues");
  $("issuesBar").innerHTML = data.issues.map(i =>
    `<button class="${i.id === currentIssue ? "active" : ""}"
       onclick="loadIssue(${i.id})">#${i.id} ${esc(i.title.slice(0, 42))} · ${esc(i.status)}</button>`
  ).join("");
}

async function loadIssue(id) {
  suggestions = [];
  render(await api("/api/issues/" + id));
}

async function send(text) {
  if (!text.trim()) return;
  try {
    let result;
    if (currentIssue === null) {
      result = await api("/api/issues", {message: text, role: role(), user: user()});
    } else {
      result = await api(`/api/issues/${currentIssue}/message`,
                         {message: text, role: role(), user: user()});
    }
    suggestions = result.suggestions || [];
    render(result.issue);
  } catch (e) { alert(e.message); }
}

async function doAction(action, params = {}) {
  try {
    const result = await api(`/api/issues/${currentIssue}/action`,
      {action, role: role(), user: user(), ...params});
    suggestions = result.suggestions || [];
    render(result.issue);
  } catch (e) { alert(e.message); }
}

async function resolveConflict(attribute, chosen) {
  await doAction("resolve_conflict", {attribute, chosen_value: chosen});
}

$("chatForm").onsubmit = (e) => {
  e.preventDefault();
  const text = $("chatInput").value;
  $("chatInput").value = "";
  send(text);
};

$("followupsBtn").onclick = async () => {
  const data = await api("/api/followups/run", {});
  alert("Follow-up engine created " + data.created.length + " new follow-up(s).");
  if (currentIssue) loadIssue(currentIssue);
};

$("resetBtn").onclick = async () => {
  if (!confirm("Reset all demo data (issues, sandbox)?")) return;
  await api("/api/reset", {role: role()});
  currentIssue = null; suggestions = [];
  location.reload();
};

(async function init() {
  const health = await api("/api/health");
  $("provider").textContent = "LLM: " + health.llm_provider;
  $("chainBadge").textContent = health.audit_chain_valid ? "chain ✓" : "chain ✗";
  const data = await api("/api/scenarios");
  $("scenarioButtons").innerHTML = data.scenarios.map(s =>
    `<button data-id="${s.id}" title="${esc(s.message)}">${esc(s.name)}</button>`).join("");
  document.querySelectorAll("#scenarioButtons button").forEach(b =>
    b.onclick = async () => {
      currentIssue = null;
      const result = await api("/api/issues",
        {message: "", scenario: b.dataset.id, role: role(), user: user()});
      suggestions = result.suggestions || [];
      render(result.issue);
    });
  refreshIssuesBar();
})();
