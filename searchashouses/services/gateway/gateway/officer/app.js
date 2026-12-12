// Officer review page (#81): screen a listing, show listing / alerts / note side by side and
// store the officer's decision through POST /feedback.
// Seller text, alert details and the LLM note are untrusted: they are always shown with
// textContent, never inserted as HTML, so a listing cannot run code in the officer's browser.
"use strict";

const byId = (id) => document.getElementById(id);
let screening = null; // the last /screen answer

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = String(text);
  if (className) node.className = className;
  return node;
}

function say(text) {
  byId("message").textContent = text;
}

function showVerdict(result) {
  const box = byId("verdict");
  const top = result.top_score === null ? "none" : result.top_score.toFixed(3);
  const threshold = result.verdict_threshold.toFixed(3);
  box.textContent = result.verdict === "possible_match"
    ? `Possible match: top similarity ${top} >= threshold ${threshold}. Needs your review.`
    : `No match: top similarity ${top} < threshold ${threshold}.`;
  box.className = result.verdict;
  const reranker = result.versions && result.versions.reranker;
  const order = reranker ? `, alerts ordered by the re-ranker ${reranker}` : "";
  box.append(element("div", `bundle ${result.bundle_version}${order}, ${result.latency_ms} ms`, "muted"));
}

function showAlerts(result) {
  const box = byId("alerts");
  box.replaceChildren();
  box.className = "";
  if (result.candidates.length === 0) {
    box.append(element("p", "No alerts found.", "muted"));
    return;
  }
  const cited = new Set((result.note && result.note.cited_alerts) || []);
  for (const alert of result.candidates) {
    const item = element("div", null, cited.has(alert.alert_id) ? "alert cited" : "alert");
    const label = cited.has(alert.alert_id) ? `${alert.alert_id} (cited in the note)` : alert.alert_id;
    item.append(element("span", alert.score.toFixed(3), "score"), element("strong", label));
    const product = [alert.product, alert.brand, alert.name, alert.model].filter(Boolean);
    item.append(element("div", product.length ? product.join(" | ") : "no product details"));
    const reranked = typeof alert.rerank_score === "number" ? `re-ranker ${alert.rerank_score.toFixed(2)}` : null;
    const facts = [alert.category, (alert.risk_types || []).join(", "), alert.publication_date, reranked];
    item.append(element("div", facts.filter(Boolean).join(" | "), "muted"));
    if (typeof alert.url === "string" && alert.url.startsWith("https://")) {
      const link = element("a", "Open the alert on Safety Gate");
      link.href = alert.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      item.append(link);
    }
    box.append(item);
  }
}

const NO_NOTE = {
  no_match: "No note: no alert is close enough.",
  not_requested: "No note was requested.",
  unavailable: "The note service did not answer; the alerts are still shown.",
};

function showNote(result) {
  const box = byId("note");
  box.replaceChildren();
  box.className = "";
  box.append(element("span", `note: ${result.note_source}`, "badge"));
  if (result.note) {
    box.append(element("p", result.note.summary), element("p", result.note.hazard_plain, "muted"));
  } else {
    box.append(element("p", NO_NOTE[result.note_source] || "No note.", "muted"));
  }
  if (result.hazards.length) {
    const hazards = result.hazards.map((h) => `${h.risk_type} ${h.score.toFixed(2)}`);
    box.append(element("p", `Predicted risk types: ${hazards.join(", ")}`, "muted"));
  }
}

function showDecision(result) {
  const select = byId("matched-alert");
  const none = element("option", "none");
  none.value = "";
  select.replaceChildren(none);
  for (const alert of result.candidates) {
    const option = element("option", alert.alert_id);
    option.value = alert.alert_id;
    select.append(option);
  }
  byId("comment").value = "";
  byId("decision").hidden = !result.screening_id;
  for (const button of document.querySelectorAll("button[data-decision]")) button.disabled = false;
  say(result.screening_id ? "" : "No database: decisions cannot be stored.");
}

async function screen(event) {
  event.preventDefault();
  const form = new FormData(event.target);
  const body = {
    listing_id: form.get("listing_id"),
    title: form.get("title"),
    description: form.get("description"),
    include_note: true,
  };
  if (form.get("brand")) body.brand = form.get("brand");
  if (form.get("language")) body.language = form.get("language");
  say("Screening...");
  const response = await fetch("/screen", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    say(`Screening failed: HTTP ${response.status}`);
    return;
  }
  screening = await response.json();
  showVerdict(screening);
  showAlerts(screening);
  showNote(screening);
  showDecision(screening);
}

async function decide(button) {
  const body = { screening_id: screening.screening_id, decision: button.dataset.decision };
  const matched = byId("matched-alert").value;
  if (body.decision === "confirmed_match" && !matched) {
    say("Choose the matched alert first.");
    return;
  }
  if (matched) body.matched_alert_id = matched;
  const comment = byId("comment").value.trim();
  if (comment) body.comment = comment;
  const response = await fetch("/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const answer = await response.json();
  if (!response.ok) {
    say(`Not stored: ${JSON.stringify(answer.detail || response.status)}`);
    return;
  }
  for (const other of document.querySelectorAll("button[data-decision]")) other.disabled = true;
  say(`Decision "${body.decision}" stored (decision ${answer.decision_id}).`);
}

byId("listing-form").addEventListener("submit", screen);
for (const button of document.querySelectorAll("button[data-decision]")) {
  button.addEventListener("click", () => decide(button));
}
