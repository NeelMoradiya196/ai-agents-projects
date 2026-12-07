// Review Sifter front end. Plain JS, no build step. Every piece of review text is
// inserted with textContent or escaped, never as raw HTML.
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const SENT = ["positive", "negative", "mixed", "neutral"];
let tab = "file", jobId = null, report = null, startedAt = 0;

fetch("/api/health").then((r) => r.json()).then((h) => {
  const b = $("#aiBadge");
  b.textContent = h.ai ? "AI analysis on" : "Offline mode";
  b.classList.toggle("off", !h.ai);
  b.title = h.ai ? `Model: ${h.model}` : "No AI key on this server: offline methods are used";
  if (h.max_reviews) $("#maxRev").textContent = Number(h.max_reviews).toLocaleString("en-IN");
}).catch(() => { $("#aiBadge").textContent = "server offline"; });

// ---- light / dark theme ----
const themeBtn = $("#themeToggle"), darkQuery = matchMedia("(prefers-color-scheme: dark)");
function savedTheme() { try { return localStorage.getItem("theme"); } catch { return null; } }
function setTheme(t, save) {
  document.documentElement.setAttribute("data-theme", t);
  const label = t === "dark" ? "Switch to light mode" : "Switch to dark mode";
  themeBtn.setAttribute("aria-label", label); themeBtn.title = label;
  document.querySelector('meta[name="theme-color"]').content = t === "dark" ? "#08090b" : "#16181d";
  if (save) try { localStorage.setItem("theme", t); } catch { /* private mode: choice lasts this visit */ }
}
setTheme(document.documentElement.getAttribute("data-theme") || "light", false);
themeBtn.addEventListener("click", () => setTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark", true));
// follow the device setting until the visitor picks a theme themselves
darkQuery.addEventListener("change", (e) => { if (!savedTheme()) setTheme(e.matches ? "dark" : "light", false); });

// ---- input ----
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => {
  tab = b.dataset.tab;
  document.querySelectorAll(".tabs button").forEach((x) => x.setAttribute("aria-selected", x === b));
  document.querySelectorAll(".tabpanel").forEach((p) => (p.hidden = p.dataset.panel !== tab));
}));
const drop = $("#drop"), fileInput = $("#file");
fileInput.addEventListener("change", () => { $("#fileName").textContent = fileInput.files[0]?.name || "Choose a file or drop it here"; });
["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (ev) => {
  if (ev.dataTransfer.files.length) { fileInput.files = ev.dataTransfer.files; fileInput.dispatchEvent(new Event("change")); }
});

$("#go").addEventListener("click", async () => {
  $("#formError").textContent = "";
  const fd = new FormData();
  if (tab === "file") {
    if (!fileInput.files[0]) return ($("#formError").textContent = "Choose a file first.");
    fd.append("file", fileInput.files[0]);
  } else if (tab === "paste") {
    const t = $("#paste").value.trim();
    if (!t) return ($("#formError").textContent = "Paste some reviews first.");
    fd.append("text", t);
  } else fd.append("sample", "1");
  for (const k of ["business", "signature", "contact"]) fd.append(k, $("#" + k).value);
  fd.append("reply_scope", $("#scope").value);
  $("#go").disabled = true;
  try {
    const r = await fetch("/api/analyse", { method: "POST", body: fd });
    const body = await r.json();
    if (!r.ok) throw new Error(body.error || "Request failed");
    jobId = body.job;
    const d = body.detected;
    $("#detected").textContent = `Read ${d.loaded} reviews` + (d.columns?.rating ? ` · ratings from “${d.columns.rating}”` : "") +
      (d.columns?.text && d.columns.text !== "text" ? ` · text from “${d.columns.text}”` : "") +
      (d.empty_skipped ? ` · ${d.empty_skipped} empty rows skipped` : "") + (d.truncated_at ? ` · first ${d.truncated_at} only` : "");
    $("#results").hidden = true;
    $("#progressCard").hidden = false;
    startedAt = Date.now();
    poll();
  } catch (e) {
    $("#formError").textContent = e.message;
    $("#go").disabled = false;
  }
});

async function poll() {
  try {
    const r = await fetch(`/api/jobs/${jobId}`);
    const j = await r.json();
    if (!r.ok) throw new Error(j.error);
    $("#step").textContent = j.state === "running" ? `${j.step}…` : j.step;
    $("#elapsed").textContent = `${Math.round((Date.now() - startedAt) / 1000)} s`;
    const stages = ["Checking reviews", "Reading reviews", "Finding themes", "Writing summary", "Drafting replies"];
    const i = Math.max(0, stages.indexOf(j.step));
    $("#barFill").style.width = `${Math.min(97, ((i + j.pct / 100) / stages.length) * 100 + 4)}%`;
    if (j.state === "running") return setTimeout(poll, 1200);
    $("#go").disabled = false;
    if (j.state === "error") throw new Error(j.error);
    $("#progressCard").hidden = true;
    report = j.result;
    render();
  } catch (e) {
    $("#go").disabled = false;
    $("#progressCard").hidden = true;
    $("#formError").textContent = e.message;
  }
}

// ---- results ----
function sentBar(counts, el) {
  const total = SENT.reduce((a, s) => a + (counts[s] || 0), 0) || 1;
  el.innerHTML = SENT.filter((s) => counts[s]).map((s) =>
    `<span class="s-${s}" style="width:${(100 * counts[s]) / total}%" title="${s}: ${counts[s]}"></span>`).join("");
}

function render() {
  const st = report.stats;
  $("#results").hidden = false;
  $("#summaryText").textContent = report.summary;
  $("#summaryNote").textContent = (report.summary_source === "ai"
    ? "Written by AI; every number in it was checked against the computed figures."
    : "Generated from the computed figures.") + ` · analysed in ${report.seconds} s`;
  const tiles = [
    [st.analysed, "reviews analysed"],
    [st.average_rating ?? "–", "average rating / 5"],
    [`${st.sentiment_pct.positive}%`, "positive"],
    [`${st.sentiment_pct.negative}%`, "negative"],
    [report.themes.length, "themes"],
    [st.urgent.length, "urgent"],
  ];
  $("#tiles").innerHTML = tiles.map(([v, l]) => `<div class="tile"><b>${esc(v)}</b><span>${esc(l)}</span></div>`).join("");
  sentBar(st.sentiment, $("#sentBar"));
  $("#sentLegend").innerHTML = SENT.map((s) => `<span><i class="s-${s}"></i>${s} ${st.sentiment[s]}</span>`).join("");
  $("#warnings").innerHTML = report.warnings.map((w) => `<div class="warn">${esc(w)}</div>`).join("");

  const byId = Object.fromEntries(report.reviews.map((r) => [r.id, r]));
  $("#themes").innerHTML = report.themes.map((g) => `
    <li><details><summary>
      <span><span class="name">${esc(g.name)}</span><br><span class="muted small">${esc(g.summary)}</span></span>
      <span class="mini" aria-hidden="true">${SENT.filter((s) => g.sentiment[s]).map((s) =>
        `<span class="s-${s}" style="width:${(100 * g.sentiment[s]) / g.size}%"></span>`).join("")}</span>
      <span class="count">${g.size} · ${g.share}%</span>
    </summary><div class="body">
      <p class="small muted">${SENT.map((s) => `${g.sentiment[s]} ${s}`).join(" · ")}</p>
      ${g.quotes.map((q) => `<blockquote class="quote">${esc(q.text)}<br><small>${esc(q.id)} · ${esc(q.sentiment)}</small></blockquote>`).join("")}
    </div></details></li>`).join("");

  const setAside = Object.entries(st.set_aside);
  const att = [
    ["Urgent", "Safety, health, legal or harassment. Read these first.", st.urgent],
    ["Stars don't match the words", "Sarcasm or a wrong click, worth a second look.", st.rating_mismatch],
    ["Possible prompt injection", "Text that tries to instruct the AI. Handled as plain data.", st.injection],
    ["Set aside", setAside.length ? setAside.map(([k, v]) => `${v} ${k}`).join(", ") : "Nothing set aside.",
      report.reviews.filter((r) => r.issue).map((r) => r.id)],
  ];
  $("#attention").innerHTML = att.map(([t, d, ids]) => `<div class="att"><h3>${esc(t)} (${ids.length})</h3><p>${esc(d)}</p>
    <div class="chips">${ids.slice(0, 30).map((i) => `<span class="chip" title="${esc(byId[i]?.text?.slice(0, 200))}">${esc(i)}</span>`).join("")}</div></div>`).join("") +
    (st.pii_masked ? `<div class="att"><h3>Personal data masked (${st.pii_masked})</h3><p>Emails, phone numbers and links were hidden before any AI call.</p></div>` : "");

  $("#replies").innerHTML = report.replies.length ? report.replies.map((x, n) => {
    const r = byId[x.id];
    const chips = [x.escalate && "escalate to a manager", ...x.problems].filter(Boolean);
    return `<article class="reply" data-n="${n}">
      <p class="orig"><b>${esc(x.id)}</b> · ${esc(r.sentiment)}${r.rating ? ` · ${esc(r.rating)}★` : ""} — ${esc(r.text.slice(0, 260))}${r.text.length > 260 ? "…" : ""}</p>
      <label class="sr" for="rep${n}">Reply to ${esc(x.id)}</label>
      <textarea id="rep${n}" placeholder="${x.status === "write manually" ? "Write this reply yourself." : ""}">${esc(x.reply)}</textarea>
      <div class="row"><span class="chip ${x.status === "draft" ? "" : "bad"}">${esc(x.status)}</span>
        ${chips.map((c) => `<span class="chip bad">${esc(c)}</span>`).join("")}
        <span style="flex:1"></span>
        <button class="btn copy">Copy</button><button class="btn approve" aria-pressed="false">Approve</button></div>
    </article>`;
  }).join("") : `<p class="muted">No reply drafts${report.warnings.length ? " (AI unavailable)" : ""}.</p>`;
  document.querySelectorAll(".reply").forEach((el) => {
    $(".copy", el).addEventListener("click", () => navigator.clipboard.writeText($("textarea", el).value));
    $(".approve", el).addEventListener("click", (e) => {
      const on = el.classList.toggle("approved");
      e.target.setAttribute("aria-pressed", on);
      e.target.textContent = on ? "Approved ✓" : "Approve";
    });
  });
  renderTable();
  $("#dlExcel").href = `/api/jobs/${jobId}/excel`;
  $("#results").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}

function renderTable() {
  const q = $("#search").value.toLowerCase(), f = $("#filterSent").value;
  const rows = report.reviews.filter((r) => (!q || r.text.toLowerCase().includes(q) || (r.theme_name || "").toLowerCase().includes(q)) &&
    (!f || (f === "set-aside" ? r.issue : r.sentiment === f && !r.issue)));
  $("#table tbody").innerHTML = rows.slice(0, 1000).map((r) => `<tr><td>${esc(r.id)}</td><td>${esc(r.text)}</td><td>${esc(r.rating ?? "")}</td>
    <td>${r.issue ? `<span class="chip bad">${esc(r.issue)}</span>` : esc(r.sentiment)}</td><td>${esc(r.theme_name || "")}</td><td>${esc(r.language)}</td></tr>`).join("");
}
$("#search").addEventListener("input", () => report && renderTable());
$("#filterSent").addEventListener("change", () => report && renderTable());

$("#dlJson").addEventListener("click", () => download("review_summary.json", JSON.stringify(report, null, 2), "application/json"));
$("#exportReplies").addEventListener("click", () => {
  const rows = [...document.querySelectorAll(".reply.approved")].map((el) => {
    const x = report.replies[el.dataset.n];
    return [x.id, $("textarea", el).value];
  });
  if (!rows.length) return alert("Approve at least one reply first.");
  const csv = "review_id,reply\n" + rows.map((r) => r.map((c) => `"${String(c).replace(/"/g, '""')}"`).join(",")).join("\n");
  download("approved_replies.csv", "﻿" + csv, "text/csv");
});
function download(name, text, type) {
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(new Blob([text], { type })), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
