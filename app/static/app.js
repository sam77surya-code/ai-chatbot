const state = {
  sessionId: localStorage.getItem("novacart_session_id") || generateSessionId(),
  sending: false,
};

function generateSessionId() {
  const id = "sess_" + Math.random().toString(16).slice(2, 12);
  localStorage.setItem("novacart_session_id", id);
  return id;
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}

function formatBotText(text) {
  const escaped = escapeHtml(text);
  return escaped.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
}

const chatMessagesEl = document.getElementById("chatMessages");
const quickRepliesEl = document.getElementById("quickReplies");
const chatFormEl = document.getElementById("chatForm");
const chatInputEl = document.getElementById("chatInput");
const sendBtnEl = document.getElementById("sendBtn");
const sessionIdLabelEl = document.getElementById("sessionIdLabel");

function updateSessionBadge() {
  sessionIdLabelEl.textContent = state.sessionId;
}

function appendMessage(role, text, meta = {}) {
  const row = document.createElement("div");
  row.className = `msg-row ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  if (role === "bot") {
    bubble.innerHTML = formatBotText(text);
  } else {
    bubble.textContent = text;
  }
  row.appendChild(bubble);

  if (role === "bot" && meta.intent) {
    const metaRow = document.createElement("div");
    metaRow.className = "msg-meta";

    const confPct = Math.round((meta.confidence || 0) * 100);
    metaRow.innerHTML = `
      <span class="badge">${escapeHtml(meta.intent)} (${confPct}%)</span>
      <span class="badge">${escapeHtml(meta.category || "General")}</span>
      ${meta.context_applied ? '<span class="badge context">Context Applied</span>' : ""}
      ${meta.response_time_ms !== undefined ? `<span>${meta.response_time_ms} ms</span>` : ""}
    `;

    if (meta.log_id) {
      const fbGroup = document.createElement("span");
      fbGroup.className = "feedback-group";

      const upBtn = document.createElement("button");
      upBtn.type = "button";
      upBtn.className = `fb-btn ${meta.feedback === 1 ? "active-up" : ""}`;
      upBtn.textContent = "👍";
      upBtn.title = "Helpful";
      upBtn.onclick = () => sendFeedback(meta.log_id, 1, upBtn, downBtn);

      const downBtn = document.createElement("button");
      downBtn.type = "button";
      downBtn.className = `fb-btn ${meta.feedback === -1 ? "active-down" : ""}`;
      downBtn.textContent = "👎";
      downBtn.title = "Not helpful";
      downBtn.onclick = () => sendFeedback(meta.log_id, -1, upBtn, downBtn);

      fbGroup.append(upBtn, downBtn);
      metaRow.appendChild(fbGroup);
    }

    row.appendChild(metaRow);
  }

  chatMessagesEl.appendChild(row);
  chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
}

function renderQuickReplies(chips = []) {
  quickRepliesEl.innerHTML = "";
  chips.forEach((chipText) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "quick-chip";
    btn.textContent = chipText;
    btn.onclick = () => {
      if (chipText.toLowerCase().includes("support ticket")) {
        openTicketModal();
      } else {
        sendChatMessage(chipText);
      }
    };
    quickRepliesEl.appendChild(btn);
  });
}

async function sendFeedback(logId, rating, upBtn, downBtn) {
  try {
    const res = await fetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ log_id: logId, rating }),
    });
    if (res.ok) {
      upBtn.classList.toggle("active-up", rating === 1);
      downBtn.classList.toggle("active-down", rating === -1);
    }
  } catch (err) {
    console.error("Failed to record feedback:", err);
  }
}

async function sendChatMessage(text) {
  const message = text.trim();
  if (!message || state.sending) return;

  state.sending = true;
  sendBtnEl.disabled = true;
  appendMessage("user", message);
  chatInputEl.value = "";
  renderQuickReplies([]);

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        session_id: state.sessionId,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      appendMessage("bot", data.detail || "Something went wrong. Please try again.");
      return;
    }
    state.sessionId = data.session_id;
    localStorage.setItem("novacart_session_id", state.sessionId);
    updateSessionBadge();

    appendMessage("bot", data.reply, {
      log_id: data.log_id,
      intent: data.intent,
      category: data.category,
      confidence: data.confidence,
      context_applied: data.context_applied,
      response_time_ms: data.response_time_ms,
    });
    renderQuickReplies(data.quick_replies || []);
  } catch (err) {
    appendMessage("bot", "Unable to reach the chatbot server. Please check that FastAPI is running.");
  } finally {
    state.sending = false;
    sendBtnEl.disabled = false;
    chatInputEl.focus();
  }
}

async function loadHealth() {
  const dot = document.getElementById("statusDot");
  const title = document.getElementById("engineStatusText");
  const meta = document.getElementById("engineMeta");
  try {
    const res = await fetch("/health");
    const data = await res.json();
    dot.classList.add("online");
    title.textContent = data.transformer_loaded
      ? "Hybrid NLP Online"
      : "NLTK TF-IDF Online";
    meta.textContent = `${data.faq_count} FAQs indexed • Engine: ${data.nlp_engine}`;
  } catch {
    title.textContent = "Server Offline";
    meta.textContent = "Could not connect to /health";
  }
}

async function loadHistory() {
  chatMessagesEl.innerHTML = "";
  try {
    const res = await fetch(`/api/sessions/${encodeURIComponent(state.sessionId)}/history`);
    const data = await res.json();
    if (data.history && data.history.length > 0) {
      data.history.forEach((turn) => {
        appendMessage("user", turn.user_message);
        appendMessage("bot", turn.bot_response, {
          log_id: turn.id,
          intent: turn.detected_intent,
          category: turn.category,
          confidence: turn.confidence,
          context_applied: turn.context_applied,
          response_time_ms: turn.response_time_ms,
          feedback: turn.feedback,
        });
      });
    } else {
      appendMessage(
        "bot",
        "Hi! I'm **NovaCart AI**, your customer support assistant powered by NLTK & Transformers. Ask me about tracking an order, shipping times, returns, refunds, billing, or product warranties!",
        { intent: "greeting", category: "General", confidence: 1.0 }
      );
      renderQuickReplies([
        "Track my order",
        "How long does shipping take?",
        "What is your return policy?",
        "Talk to human support",
      ]);
    }
  } catch {
    appendMessage("bot", "Welcome to NovaCart AI Support! How can I help you today?");
  }
}

async function loadAnalyticsAndLogs() {
  try {
    const [analyticsRes, logsRes, ticketsRes] = await Promise.all([
      fetch("/api/analytics"),
      fetch("/api/logs?limit=30"),
      fetch("/api/tickets?limit=20"),
    ]);
    const analytics = await analyticsRes.json();
    const logsData = await logsRes.json();
    const ticketsData = await ticketsRes.json();

    document.getElementById("kpiTotal").textContent = analytics.total_interactions;
    document.getElementById("kpiSessions").textContent = analytics.unique_sessions;
    document.getElementById("kpiConf").textContent = `${Math.round(analytics.avg_confidence * 100)}%`;
    document.getElementById("kpiLatency").textContent = `${analytics.avg_latency_ms} ms`;
    document.getElementById("kpiContext").textContent = analytics.contextual_turns;
    document.getElementById("kpiSat").textContent =
      analytics.satisfaction_rate_pct !== null ? `${analytics.satisfaction_rate_pct}%` : "N/A";

    const intentsEl = document.getElementById("topIntentsList");
    intentsEl.innerHTML = "";
    const topIntents = analytics.top_intents || [];
    const maxCount = topIntents.length ? topIntents[0].count : 1;
    if (!topIntents.length) {
      intentsEl.innerHTML = '<p class="subtitle">No interactions logged yet.</p>';
    } else {
      topIntents.forEach((item) => {
        const pct = Math.round((item.count / maxCount) * 100);
        const row = document.createElement("div");
        row.className = "intent-bar-row";
        row.innerHTML = `
          <div class="intent-bar-head">
            <span>${escapeHtml(item.intent)} <small class="subtitle">(${escapeHtml(item.category)})</small></span>
            <span>${item.count}</span>
          </div>
          <div class="intent-bar-track"><div class="intent-bar-fill" style="width:${pct}%"></div></div>
        `;
        intentsEl.appendChild(row);
      });
    }

    const ticketsEl = document.getElementById("ticketsList");
    ticketsEl.innerHTML = "";
    const tickets = ticketsData.tickets || [];
    if (!tickets.length) {
      ticketsEl.innerHTML = '<p class="subtitle">No support tickets created yet.</p>';
    } else {
      tickets.forEach((t) => {
        const item = document.createElement("div");
        item.className = "ticket-item";
        item.innerHTML = `
          <strong>${escapeHtml(t.ticket_id)} • ${escapeHtml(t.subject)}</strong>
          <div class="subtitle">${escapeHtml(t.customer_email)} ${t.order_id ? "• " + escapeHtml(t.order_id) : ""} • ${escapeHtml(t.status)}</div>
        `;
        ticketsEl.appendChild(item);
      });
    }

    const tbody = document.getElementById("logsTableBody");
    tbody.innerHTML = "";
    (logsData.logs || []).forEach((log) => {
      const tr = document.createElement("tr");
      const fbLabel = log.feedback === 1 ? "👍" : log.feedback === -1 ? "👎" : "—";
      tr.innerHTML = `
        <td>#${log.id}</td>
        <td>${escapeHtml(log.created_at.replace("T", " ").replace("Z", ""))}</td>
        <td>${escapeHtml(log.user_message)}</td>
        <td><span class="badge">${escapeHtml(log.detected_intent)}</span></td>
        <td>${Math.round(log.confidence * 100)}%</td>
        <td>${log.context_applied ? "Yes" : "No"}</td>
        <td>${log.response_time_ms} ms</td>
        <td>${fbLabel}</td>
      `;
      tbody.appendChild(tr);
    });
  } catch (err) {
    console.error("Error loading analytics:", err);
  }
}

async function loadFaqs(query = "") {
  const faqGrid = document.getElementById("faqGrid");
  try {
    const url = query ? `/api/faqs?q=${encodeURIComponent(query)}` : "/api/faqs";
    const res = await fetch(url);
    const data = await res.json();
    faqGrid.innerHTML = "";
    (data.faqs || []).forEach((faq) => {
      const card = document.createElement("div");
      card.className = "faq-card";
      card.innerHTML = `
        <div><span class="badge">${escapeHtml(faq.category)}</span></div>
        <strong>${escapeHtml(faq.intent)}</strong>
        <p>${formatBotText(faq.response)}</p>
      `;
      faqGrid.appendChild(card);
    });
  } catch (err) {
    console.error("Failed to load FAQs:", err);
  }
}

// Navigation tabs
document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-view").forEach((v) => v.classList.remove("active"));
    btn.classList.add("active");
    const target = btn.dataset.tab;
    document.getElementById(`tab-${target}`).classList.add("active");
    if (target === "logs") loadAnalyticsAndLogs();
    if (target === "faqs") loadFaqs(document.getElementById("faqSearchInput").value);
  });
});

// Prompt starters
document.querySelectorAll(".starter-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelector('.nav-btn[data-tab="chat"]').click();
    sendChatMessage(btn.dataset.prompt);
  });
});

// New session
document.getElementById("newSessionBtn").addEventListener("click", () => {
  state.sessionId = generateSessionId();
  updateSessionBadge();
  loadHistory();
});

// Refresh logs & FAQ search
document.getElementById("refreshLogsBtn").addEventListener("click", loadAnalyticsAndLogs);
document.getElementById("faqSearchInput").addEventListener("input", (e) => {
  loadFaqs(e.target.value);
});

// Chat submit
chatFormEl.addEventListener("submit", (e) => {
  e.preventDefault();
  sendChatMessage(chatInputEl.value);
});

// Ticket modal
const ticketModalEl = document.getElementById("ticketModal");
function openTicketModal() {
  ticketModalEl.classList.remove("hidden");
}
function closeTicketModal() {
  ticketModalEl.classList.add("hidden");
}

document.getElementById("openTicketModalBtn").addEventListener("click", openTicketModal);
document.getElementById("closeTicketModalBtn").addEventListener("click", closeTicketModal);
document.getElementById("cancelTicketBtn").addEventListener("click", closeTicketModal);

document.getElementById("ticketForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const payload = {
    session_id: state.sessionId,
    customer_email: document.getElementById("ticketEmail").value.trim(),
    order_id: document.getElementById("ticketOrderId").value.trim() || null,
    subject: document.getElementById("ticketSubject").value.trim(),
    summary: document.getElementById("ticketSummary").value.trim(),
  };

  const res = await fetch("/api/tickets", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (res.ok) {
    closeTicketModal();
    e.target.reset();
    appendMessage(
      "bot",
      `Support ticket **${data.ticket_id}** has been created for **${data.customer_email}**. A specialist will reply within 2 hours.`,
      { intent: "human_escalation", category: "Support Escalation", confidence: 1.0 }
    );
  }
});

// Initialize
updateSessionBadge();
loadHealth();
loadHistory();
