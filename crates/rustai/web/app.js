// rustAI web UI: conversations, streaming replies over SSE (POST + fetch reader), minimal Markdown.
"use strict";

const $ = (id) => document.getElementById(id);
const state = { conv: null, controller: null, models: [], modelInfo: {}, personas: [], defaults: {} };

// API key (only needed when the server is started with one). Kept in this browser's localStorage.
function headers() {
  const h = { "Content-Type": "application/json" };
  const key = localStorage.getItem("rustai.apiKey");
  if (key) h.Authorization = `Bearer ${key}`;
  return h;
}
function askForKey() {
  const key = prompt("This rustAI server requires an API key (see `rustai api-key` on the server):");
  if (key === null) return false;
  localStorage.setItem("rustai.apiKey", key.trim());
  return true;
}
async function authedFetch(path, init) {
  for (;;) {
    const res = await fetch(path, { ...init, headers: headers() });
    if (res.status !== 401 || !askForKey()) return res;
  }
}

async function api(path, opts = {}) {
  const res = await authedFetch(path, { ...opts, body: opts.body ? JSON.stringify(opts.body) : undefined });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data?.error?.message || res.statusText);
  return data;
}

// ---------- Markdown (escaped first, then a small safe subset) ----------
function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}
function inline(s) {
  return s
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
}
function markdown(src) {
  const parts = src.split(/```/);
  let html = "";
  parts.forEach((part, i) => {
    if (i % 2 === 1) {
      const nl = part.indexOf("\n");
      const code = nl >= 0 ? part.slice(nl + 1) : part;
      html += `<pre><code>${escapeHtml(code.replace(/\n$/, ""))}</code></pre>`;
    } else {
      for (const block of part.split(/\n{2,}/)) {
        if (!block.trim()) continue;
        const lines = escapeHtml(block.trim()).split("\n");
        if (lines.every((l) => /^\s*([-*]|\d+\.)\s+/.test(l))) {
          const tag = /^\s*\d+\./.test(lines[0]) ? "ol" : "ul";
          html += `<${tag}>${lines.map((l) => `<li>${inline(l.replace(/^\s*([-*]|\d+\.)\s+/, ""))}</li>`).join("")}</${tag}>`;
        } else if (/^#{1,6}\s/.test(lines[0]) && lines.length === 1) {
          const level = Math.min(lines[0].match(/^#+/)[0].length + 2, 6);
          html += `<h${level}>${inline(lines[0].replace(/^#+\s*/, ""))}</h${level}>`;
        } else {
          html += `<p>${inline(lines.join("<br>"))}</p>`;
        }
      }
    }
  });
  return html;
}

// ---------- rendering ----------
function renderMessage(role, content, meta) {
  const el = document.createElement("div");
  el.className = `msg ${role}`;
  setContent(el, role, content);
  if (meta) {
    const m = document.createElement("div");
    m.className = "meta";
    m.textContent = meta;
    el.appendChild(m);
  }
  $("messages").querySelector(".empty")?.remove();
  $("messages").appendChild(el);
  scrollDown();
  return el;
}
function setContent(el, role, content) {
  if (role === "user") {
    el.textContent = content;
    return;
  }
  // Reasoning models wrap their thinking in <think>…</think>: show it folded, apart from the answer.
  const t = content.trimStart();
  if (t.startsWith("<think>")) {
    const end = t.indexOf("</think>");
    const thought = (end < 0 ? t.slice(7) : t.slice(7, end)).trim();
    const answer = end < 0 ? "" : t.slice(end + 8);
    const open = el.querySelector("details.think")?.open ? " open" : "";
    el.innerHTML =
      `<details class="think"${open}><summary>${end < 0 ? "Thinking…" : "Reasoning"}</summary><div>${escapeHtml(thought).replace(/\n/g, "<br>")}</div></details>` +
      markdown(answer);
  } else {
    el.innerHTML = markdown(content);
  }
}
function scrollDown() {
  const m = $("messages");
  m.scrollTop = m.scrollHeight;
}
function emptyState() {
  $("messages").innerHTML = `<div class="empty"><h2>rustAI</h2><p>Running locally on your own hardware (NPU, CPU or integrated GPU). Ask anything.</p></div>`;
}
function fillSelect(sel, items, value, label = (i) => i) {
  sel.innerHTML = items.map((i) => `<option value="${escapeHtml(i)}">${escapeHtml(label(i))}</option>`).join("");
  if (value) sel.value = value;
}
// "qwen3.5-0.8b-int4-ov · CPU · vision"
function modelLabel(id) {
  const m = state.modelInfo[id];
  if (!m) return id;
  const kind = m.kind === "vlm" ? " · vision" : m.moe ? " · MoE" : "";
  return `${id} · ${m.device.toUpperCase()}${kind}`;
}
function fillModels(value) {
  fillSelect($("model"), state.models, value, modelLabel);
  const m = state.modelInfo[$("model").value];
  $("device").textContent = m ? m.device.toUpperCase() : "—";
}

async function loadState() {
  const s = await api("/api/state");
  state.models = s.models.map((m) => m.id);
  state.modelInfo = Object.fromEntries(s.models.map((m) => [m.id, m]));
  state.personas = s.personas.map((p) => p.name);
  state.defaults = { model: s.default_model || state.models[0], persona: s.default_persona };
  fillModels(state.defaults.model);
  fillSelect($("persona"), state.personas, state.defaults.persona);
  if (!state.models.length) {
    $("status").textContent = "No models installed. Run `rustai pull <hf-repo>` first.";
  }
}

// Destructive buttons need a second click within a few seconds ("Delete?") instead of a modal dialog.
function confirmClick(btn, action, label = "Delete?") {
  btn.addEventListener("click", async (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (!btn.classList.contains("confirm")) {
      btn.dataset.label = btn.textContent;
      btn.textContent = label;
      btn.classList.add("confirm");
      btn._timer = setTimeout(() => {
        btn.textContent = btn.dataset.label;
        btn.classList.remove("confirm");
      }, 4000);
      return;
    }
    clearTimeout(btn._timer);
    btn.classList.remove("confirm");
    btn.textContent = btn.dataset.label;
    btn.disabled = true;
    try {
      await action();
    } catch (err) {
      $("status").textContent = `Error: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  });
}

async function deleteConversation(id) {
  await api(`/api/conversations/${id}`, { method: "DELETE" });
  if (state.conv?.id === id) {
    history.replaceState(null, "", "#");
    await openConversation(null);
  } else {
    await loadConversations();
  }
}

async function loadConversations() {
  const list = await api("/api/conversations");
  state.conversations = list;
  const nav = $("conversations");
  nav.innerHTML = "";
  for (const c of list) {
    const row = document.createElement("div");
    row.className = "conv-row" + (state.conv?.id === c.id ? " active" : "");
    const a = document.createElement("a");
    a.href = `#${c.id}`;
    a.textContent = c.title;
    a.title = `${c.title} · ${c.model}`;
    const del = document.createElement("button");
    del.className = "conv-del";
    del.textContent = "🗑";
    del.title = "Delete this chat";
    del.setAttribute("aria-label", `Delete chat: ${c.title}`);
    confirmClick(del, () => deleteConversation(c.id));
    row.append(a, del);
    nav.appendChild(row);
  }
  $("delete-all").hidden = list.length === 0;
}

async function openConversation(id) {
  if (!id) {
    state.conv = null;
    $("title").value = "";
    fillModels(state.defaults.model);
    fillSelect($("persona"), state.personas, state.defaults.persona);
    emptyState();
    await loadConversations();
    return;
  }
  const { conversation, messages } = await api(`/api/conversations/${id}`);
  state.conv = conversation;
  $("title").value = conversation.title;
  fillModels(conversation.model);
  fillSelect($("persona"), state.personas, conversation.persona);
  $("messages").innerHTML = "";
  if (!messages.length) emptyState();
  for (const m of messages) {
    renderMessage(m.role, m.content, m.tokens_per_sec ? `${m.tokens_per_sec.toFixed(1)} tok/s` : "");
  }
  await loadConversations();
}

// ---------- sending / streaming ----------
async function ensureConversation() {
  if (state.conv) return state.conv;
  state.conv = await api("/api/conversations", {
    method: "POST",
    body: { model: $("model").value, persona: $("persona").value },
  });
  history.replaceState(null, "", `#${state.conv.id}`);
  return state.conv;
}

function setBusy(busy) {
  $("send").disabled = busy;
  $("regenerate").disabled = busy;
  $("stop").hidden = !busy;
}

async function stream(body) {
  const conv = await ensureConversation();
  const el = renderMessage("assistant", "");
  // Tool activity goes above the answer text, which streams into its own box.
  const toolsBox = document.createElement("div");
  toolsBox.className = "tools";
  const answerBox = document.createElement("div");
  el.append(toolsBox, answerBox);
  const toolRows = {};
  let text = "";
  setBusy(true);
  $("status").textContent = "Thinking on NPU…";
  state.controller = new AbortController();
  try {
    const res = await authedFetch(`/api/conversations/${conv.id}/messages`, {
      method: "POST",
      body: JSON.stringify(body),
      signal: state.controller.signal,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err?.error?.message || res.statusText);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const frame = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        const data = frame.split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trimStart()).join("\n");
        if (!data) continue;
        const ev = JSON.parse(data);
        if (ev.type === "token") {
          text += ev.text;
          setContent(answerBox, "assistant", text);
          scrollDown();
        } else if (ev.type === "tool_call") {
          const row = document.createElement("details");
          row.className = "tool running";
          const args = Object.entries(ev.arguments || {})
            .map(([k, v]) => `${k}=${String(typeof v === "string" ? v : JSON.stringify(v)).slice(0, 60)}`)
            .join(", ");
          row.innerHTML = `<summary><span class="icon">⚙</span> <b>${escapeHtml(ev.name)}</b>(${escapeHtml(args)})</summary>`;
          toolsBox.appendChild(row);
          toolRows[ev.id] = row;
          $("status").textContent = `Running ${ev.name}…`;
          scrollDown();
        } else if (ev.type === "tool_result") {
          const row = toolRows[ev.id];
          if (row) {
            row.className = `tool ${ev.ok ? "ok" : "failed"}`;
            row.querySelector(".icon").textContent = ev.ok ? "✓" : "✗";
            const pre = document.createElement("pre");
            pre.textContent = ev.output;
            row.appendChild(pre);
          }
          $("status").textContent = "Thinking…";
        } else if (ev.type === "status") {
          $("status").textContent = ev.text;
        } else if (ev.type === "error") {
          $("status").textContent = `Error: ${ev.text}`;
        } else if (ev.type === "done") {
          const s = ev.stats;
          $("status").textContent = `${s.output_tokens} tokens · ${s.tokens_per_sec.toFixed(1)} tok/s · first token ${(s.ttft_ms / 1000).toFixed(2)}s`;
          const meta = document.createElement("div");
          meta.className = "meta";
          meta.textContent = `${s.tokens_per_sec.toFixed(1)} tok/s`;
          el.appendChild(meta);
        }
      }
    }
  } catch (e) {
    $("status").textContent = e.name === "AbortError" ? "Stopped." : `Error: ${e.message}`;
    if (!text) el.remove();
  } finally {
    state.controller = null;
    setBusy(false);
    await loadConversations();
  }
}

$("composer").addEventListener("submit", async (e) => {
  e.preventDefault();
  const content = $("input").value.trim();
  if (!content || state.controller) return;
  $("input").value = "";
  try {
    await ensureConversation();
  } catch (err) {
    $("status").textContent = `Error: ${err.message}`;
    return;
  }
  renderMessage("user", content);
  await stream({ content });
});
$("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    $("composer").requestSubmit();
  }
});
$("stop").addEventListener("click", () => state.controller?.abort());
$("regenerate").addEventListener("click", async () => {
  if (!state.conv || state.controller) return;
  const msgs = $("messages").querySelectorAll(".msg");
  const last = msgs[msgs.length - 1];
  if (last?.classList.contains("assistant")) last.remove();
  await stream({ regenerate: true });
});
$("new-chat").addEventListener("click", () => {
  history.replaceState(null, "", "#");
  openConversation(null);
});
confirmClick($("delete"), async () => {
  if (state.conv) await deleteConversation(state.conv.id);
});
confirmClick(
  $("delete-all"),
  async () => {
    const list = state.conversations || (await api("/api/conversations"));
    for (const c of list) await api(`/api/conversations/${c.id}`, { method: "DELETE" });
    history.replaceState(null, "", "#");
    await openConversation(null);
    $("status").textContent = `Deleted ${list.length} chat${list.length === 1 ? "" : "s"}.`;
  },
  "Click again to delete ALL chats",
);
$("title").addEventListener("change", async () => {
  if (state.conv) {
    await api(`/api/conversations/${state.conv.id}`, { method: "PATCH", body: { title: $("title").value } });
    loadConversations();
  }
});
for (const field of ["model", "persona"]) {
  $(field).addEventListener("change", async () => {
    if (state.conv) {
      state.conv = await api(`/api/conversations/${state.conv.id}`, { method: "PATCH", body: { [field]: $(field).value } });
    }
    if (field === "model") fillModels($("model").value);
  });
}
window.addEventListener("hashchange", () => openConversation(location.hash.slice(1) || null));

(async () => {
  try {
    await loadState();
    await openConversation(location.hash.slice(1) || null);
  } catch (e) {
    $("status").textContent = `Error: ${e.message}`;
  }
})();
