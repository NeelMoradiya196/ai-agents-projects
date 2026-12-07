// Sawal Jawab - front-end logic (plain JavaScript, no libraries)
(function () {
  "use strict";

  var root = document.documentElement;
  var chat = document.getElementById("chat");
  var empty = document.getElementById("empty");
  var form = document.getElementById("form");
  var input = document.getElementById("q");
  var sendBtn = document.getElementById("send");
  var themeBtn = document.getElementById("themeBtn");
  var docCount = document.getElementById("docCount");
  var busy = false;
  var msgId = 0;

  /* ---------- theme ---------- */
  var systemDark = window.matchMedia("(prefers-color-scheme: dark)");

  function currentTheme() {
    return root.dataset.theme || (systemDark.matches ? "dark" : "light");
  }
  function syncThemeColor() {
    var t = root.dataset.theme;
    var light = document.getElementById("tcLight"), dark = document.getElementById("tcDark");
    if (!t || !light || !dark) return;
    var bg = t === "dark" ? "#070a16" : "#d9e2f5";
    light.content = bg; dark.content = bg;
  }
  function updateThemeButton() {
    syncThemeColor();
    var next = currentTheme() === "dark" ? "light" : "dark";
    themeBtn.setAttribute("aria-label", "Switch to " + next + " mode");
    themeBtn.title = "Switch to " + next + " mode";
  }
  themeBtn.addEventListener("click", function () {
    var next = currentTheme() === "dark" ? "light" : "dark";
    root.dataset.theme = next;
    try { localStorage.setItem("sj-theme", next); } catch (e) {}
    updateThemeButton();
  });
  if (systemDark.addEventListener) systemDark.addEventListener("change", updateThemeButton);
  updateThemeButton();

  /* ---------- helpers ---------- */
  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
  }
  function svg(markup) {
    var wrap = document.createElement("span");
    wrap.innerHTML = markup; // static, trusted markup only
    return wrap.firstChild;
  }
  function prettyName(file) {
    return file.replace(/\.pdf$/i, "").replace(/[_]+/g, " ").replace(/\s+/g, " ").trim();
  }
  function scrollToEnd() {
    var reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    window.scrollTo({ top: document.body.scrollHeight, behavior: reduce ? "auto" : "smooth" });
  }

  // Turn the AI's plain text into safe DOM: paragraphs, "- " bullet lists, **bold**, and [n] citation buttons.
  // alias maps a passage number to the number of the source it is shown under (duplicates merged).
  var BULLET = /^\s*([-*•]|\d+[.)])\s+/;
  var NUMBERED = /^\s*\d+[.)]\s+/;
  function renderAnswer(text, id, alias) {
    var box = el("div", "answer");
    text.split(/\n{2,}/).forEach(function (block) {
      var list = null, para = null;
      block.split("\n").forEach(function (line) {
        if (!line.trim()) return;
        if (BULLET.test(line)) {
          para = null;
          var tag = NUMBERED.test(line) ? "OL" : "UL";
          if (!list || list.tagName !== tag) { list = el(tag.toLowerCase()); box.appendChild(list); }
          if (/^\s{2,}/.test(line)) list.classList.add("sub");
          var li = el("li");
          appendInline(li, line.replace(BULLET, ""), id, alias);
          list.appendChild(li);
        } else {
          list = null;
          if (para) para.appendChild(document.createElement("br"));
          else { para = el("p"); box.appendChild(para); }
          appendInline(para, line, id, alias);
        }
      });
    });
    return box;
  }
  function appendInline(parent, line, id, alias) {
    // "[2, 5]" -> "[2][5]" so each citation becomes its own button; "[1], [3]" -> "[1][3]"
    line = line.replace(/\[(\d+(?:\s*,\s*\d+)+)\]/g, function (_, g) {
      return g.split(/\s*,\s*/).map(function (n) { return "[" + n + "]"; }).join("");
    }).replace(/\]\s*,\s*\[/g, "][");
    var lastCite = null;
    var parts = line.split(/(`[^`]+`|\*\*[^*]+\*\*|\*[^*\s][^*]*\*|\[\d+\])/g);
    parts.forEach(function (part) {
      if (!part) return;
      var code = part.match(/^`([^`]+)`$/);
      if (code) { parent.appendChild(el("code", null, code[1])); lastCite = null; return; }
      var bold = part.match(/^\*\*([^*]+)\*\*$/);
      var ital = !bold && part.match(/^\*([^*]+)\*$/);
      var cite = part.match(/^\[(\d+)\]$/);
      if (bold) {
        parent.appendChild(el("strong", null, bold[1]));
      } else if (ital) {
        parent.appendChild(el("em", null, ital[1]));
      } else if (cite && alias[+cite[1]]) {
        var n = alias[+cite[1]];
        if (n === lastCite) return;          // same source cited twice in a row
        lastCite = n;
        var b = el("button", "cite", String(n));
        b.type = "button";
        b.setAttribute("aria-label", "Show source " + n);
        b.addEventListener("click", function () { openSource(id, n); });
        parent.appendChild(b);
        return;
      } else if (!cite) {
        parent.appendChild(document.createTextNode(part));
      }
      if (!cite && part.trim()) lastCite = null;
    });
  }
  function openSource(id, n) {
    var item = document.getElementById("src-" + id + "-" + n);
    if (!item) return;
    item.open = true;
    item.scrollIntoView({ block: "nearest", behavior: "smooth" });
    item.classList.remove("flash");
    void item.offsetWidth; // restart highlight
    item.classList.add("flash");
    setTimeout(function () { item.classList.remove("flash"); }, 1200);
  }

  /* ---------- message builders ---------- */
  function addUser(text) {
    chat.appendChild(el("div", "msg user", text));
  }
  function addThinking() {
    var m = el("div", "msg bot");
    var t = el("div", "thinking");
    var dots = el("span", "dots");
    dots.setAttribute("aria-hidden", "true");
    dots.innerHTML = "<i></i><i></i><i></i>";
    t.appendChild(dots);
    t.appendChild(el("span", null, "Searching the documents…"));
    m.appendChild(t);
    chat.appendChild(m);
    return m;
  }
  function addAnswer(data) {
    var id = ++msgId;
    var m = el("div", "msg bot" + (data.refused ? " refused" : ""));
    if (data.refused) {
      var label = el("div", "refuse-label");
      label.appendChild(svg('<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 8v5M12 16.5v.01"/></svg>'));
      label.appendChild(el("span", null, "Not in the Documents"));
      m.appendChild(label);
      m.appendChild(el("p", null, "I couldn't find this in the campus documents, so I won't guess. Try rephrasing, or ask the relevant office."));
      return chat.appendChild(m);
    }
    // Merge passages from the same file page / web page into one source entry
    var alias = {}, firstByKey = {}, unique = [];
    (data.sources || []).forEach(function (s) {
      var key = s.url || (s.source + "#" + s.page);
      if (!firstByKey[key]) { firstByKey[key] = s.n; unique.push(s); }
      alias[s.n] = firstByKey[key];
    });
    m.appendChild(renderAnswer(data.answer, id, alias));

    if (unique.length) {
      var wrap = el("div", "sources");
      wrap.appendChild(el("h3", null, "Sources"));
      unique.forEach(function (s) {
        var d = el("details", "src");
        d.id = "src-" + id + "-" + s.n;
        var sum = el("summary");
        sum.appendChild(el("span", "num", String(s.n)));
        var name = el("span", "name", s.url ? s.source : prettyName(s.source));
        name.title = s.source;
        sum.appendChild(name);
        sum.appendChild(el("span", "page" + (s.url ? " web" : ""), s.url ? "Website" : "p. " + s.page));
        sum.appendChild(svg('<svg class="chev" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 6l6 6-6 6"/></svg>'));
        d.appendChild(sum);
        d.appendChild(el("blockquote", null, s.snippet.trim() + (s.snippet.length >= 400 ? "…" : "")));
        if (s.url && /^https:\/\//.test(s.url)) {
          var link = el("a", "src-link", "Open page on ugac.iitmandi.ac.in");
          link.href = s.url;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          d.appendChild(link);
        }
        wrap.appendChild(d);
      });
      m.appendChild(wrap);
    }
    chat.appendChild(m);
  }
  function addError(message, question) {
    var m = el("div", "msg error");
    m.setAttribute("role", "alert");
    m.appendChild(el("p", null, message));
    var b = el("button", "retry", "Try Again");
    b.type = "button";
    b.addEventListener("click", function () { m.remove(); ask(question, true); });
    m.appendChild(b);
    chat.appendChild(m);
  }

  /* ---------- asking ---------- */
  function setBusy(state) {
    busy = state;
    sendBtn.disabled = state;
    form.setAttribute("aria-busy", state ? "true" : "false");
  }

  function ask(question, isRetry) {
    question = question.trim();
    if (!question || busy) return;
    if (empty) { empty.remove(); empty = null; }
    if (!isRetry) addUser(question);
    var thinking = addThinking();
    setBusy(true);
    scrollToEnd();

    fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: question })
    })
      .then(function (r) {
        return r.json().catch(function () { return {}; }).then(function (data) {
          if (!r.ok || data.error) throw new Error(data.error || "Something went wrong (" + r.status + ").");
          return data;
        });
      })
      .then(function (data) { thinking.remove(); addAnswer(data); })
      .catch(function (err) {
        thinking.remove();
        var msg = err && err.message ? err.message : "Couldn't reach the server.";
        if (/Failed to fetch|NetworkError|Load failed/i.test(msg)) msg = "Couldn't reach the server. Is app.py still running?";
        addError(msg, question);
      })
      .then(function () { setBusy(false); scrollToEnd(); });
  }

  form.addEventListener("submit", function (e) {
    e.preventDefault();
    var q = input.value;
    if (!q.trim() || busy) return;
    input.value = "";
    autoGrow();
    ask(q);
  });

  // Enter sends, Shift+Enter adds a new line (not while an IME is composing text)
  input.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (typeof form.requestSubmit === "function") form.requestSubmit();
      else form.dispatchEvent(new Event("submit", { cancelable: true }));
    }
  });

  function autoGrow() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 160) + "px";
  }
  input.addEventListener("input", autoGrow);

  Array.prototype.forEach.call(document.querySelectorAll(".chip"), function (chip) {
    chip.addEventListener("click", function () { ask(chip.textContent); });
  });

  /* ---------- header info ---------- */
  fetch("/api/health")
    .then(function (r) { return r.json(); })
    .then(function (d) {
      if (!d || !d.documents) return;
      var n = d.documents.length;
      if (n === 0 && d.web_pages) {
        // website-only mode (e.g. the live demo, where the PDFs are not uploaded):
        // offer example questions the website can actually answer
        docCount.textContent = "Answers from the UGAC website";
        var examples = [
          "How do I get a bonafide certificate for a passport?",
          "What are the steps after getting an internship offer?",
          "How many credits is CS-304?",
          "When was the Academic Orientation for the 2026 batch?"
        ];
        Array.prototype.forEach.call(document.querySelectorAll(".chip"), function (chip, i) {
          if (examples[i]) chip.textContent = examples[i];
        });
        return;
      }
      docCount.textContent = "Answers from " + n + " documents" + (d.web_pages ? " + UGAC website" : "");
    })
    .catch(function () {});
})();
