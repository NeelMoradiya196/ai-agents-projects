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
    var bg = t === "dark" ? "#0d0b14" : "#f5f3fb";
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
  function renderAnswer(text, id, sourceNums) {
    var box = el("div", "answer");
    var blocks = text.split(/\n{2,}/);
    blocks.forEach(function (block) {
      var lines = block.split("\n");
      var isList = lines.every(function (l) { return /^\s*([-*•]|\d+\.)\s+/.test(l) || !l.trim(); });
      if (isList) {
        var ul = el("ul");
        lines.forEach(function (l) {
          if (!l.trim()) return;
          var li = el("li");
          appendInline(li, l.replace(/^\s*([-*•]|\d+\.)\s+/, ""), id, sourceNums);
          ul.appendChild(li);
        });
        box.appendChild(ul);
      } else {
        var p = el("p");
        lines.forEach(function (l, i) {
          if (i) p.appendChild(document.createElement("br"));
          appendInline(p, l, id, sourceNums);
        });
        box.appendChild(p);
      }
    });
    return box;
  }
  function appendInline(parent, line, id, sourceNums) {
    // "[2, 5]" -> "[2][5]" so each citation becomes its own button
    line = line.replace(/\[(\d+(?:\s*,\s*\d+)+)\]/g, function (_, g) {
      return g.split(/\s*,\s*/).map(function (n) { return "[" + n + "]"; }).join("");
    });
    var parts = line.split(/(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|\[\d+\])/g);
    parts.forEach(function (part) {
      if (!part) return;
      var bold = part.match(/^\*\*([^*]+)\*\*$/);
      var ital = !bold && part.match(/^\*([^*]+)\*$/);
      var cite = part.match(/^\[(\d+)\]$/);
      if (bold) {
        parent.appendChild(el("strong", null, bold[1]));
      } else if (ital) {
        parent.appendChild(el("em", null, ital[1]));
      } else if (cite && sourceNums.indexOf(+cite[1]) !== -1) {
        var b = el("button", "cite", cite[1]);
        b.type = "button";
        b.setAttribute("aria-label", "Show source " + cite[1]);
        b.addEventListener("click", function () { openSource(id, cite[1]); });
        parent.appendChild(b);
      } else if (!cite) {
        parent.appendChild(document.createTextNode(part));
      }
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
    var nums = (data.sources || []).map(function (s) { return s.n; });
    m.appendChild(renderAnswer(data.answer, id, nums));

    if (data.sources && data.sources.length) {
      var wrap = el("div", "sources");
      wrap.appendChild(el("h3", null, "Sources"));
      data.sources.forEach(function (s) {
        var d = el("details", "src");
        d.id = "src-" + id + "-" + s.n;
        var sum = el("summary");
        sum.appendChild(el("span", "num", String(s.n)));
        var name = el("span", "name", prettyName(s.source));
        name.title = s.source;
        sum.appendChild(name);
        sum.appendChild(el("span", "page", "p. " + s.page));
        sum.appendChild(svg('<svg class="chev" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 6l6 6-6 6"/></svg>'));
        d.appendChild(sum);
        d.appendChild(el("blockquote", null, s.snippet.trim() + (s.snippet.length >= 400 ? "…" : "")));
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
      if (d && d.documents) docCount.textContent = "Answers from " + d.documents.length + " campus documents";
    })
    .catch(function () {});
})();
