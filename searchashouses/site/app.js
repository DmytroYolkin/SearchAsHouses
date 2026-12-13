// Draws every <figure data-chart="key"> from window.SAH.charts as an SVG bar chart,
// with a hover tooltip and a "show data" table. Plain JavaScript, no libraries.
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const COLORS = ["#257de0", "#f47230", "#00b894"]; // validated categorical order (dataviz palette)
  const tip = document.createElement("div");
  tip.className = "tip";
  tip.hidden = true;
  document.body.appendChild(tip);

  function el(name, attrs, parent) {
    const node = document.createElementNS(NS, name);
    for (const key in attrs) node.setAttribute(key, attrs[key]);
    if (parent) parent.appendChild(node);
    return node;
  }

  function fmt(value, unit) {
    const text = Number.isInteger(value) ? value.toLocaleString("en") : value.toFixed(value < 1 ? 3 : 2);
    return text + (unit || "");
  }

  function showTip(event, text) {
    tip.textContent = text;
    tip.hidden = false;
    tip.style.left = event.pageX + 12 + "px";
    tip.style.top = event.pageY - 28 + "px";
  }

  function draw(figure, chart) {
    const groups = chart.series.length;
    const barH = 13, gap = 2, rowGap = 12, labelW = 150, plotW = 290, right = 66;
    const rowH = groups * barH + (groups - 1) * gap;
    const legendH = (groups > 1 ? 26 : 0) + (chart.target ? 18 : 0);
    const height = legendH + chart.rows.length * (rowH + rowGap) + 22;
    const max = chart.max || Math.max(...chart.rows.flatMap((r) => r.slice(1))) * 1.1;
    const x = (v) => labelW + (Math.min(v, max) / max) * plotW;
    const svg = el("svg", { viewBox: `0 0 ${labelW + plotW + right} ${height}`, role: "img",
      "aria-label": chart.title, class: "chart" });

    if (groups > 1) {
      let lx = labelW;
      chart.series.forEach((name, i) => {
        el("rect", { x: lx, y: 4, width: 12, height: 12, rx: 3, fill: COLORS[i] }, svg);
        const t = el("text", { x: lx + 17, y: 14, class: "legend" }, svg);
        t.textContent = name;
        lx += 30 + name.length * 7;
      });
    }
    // recessive grid: 0, half, max
    [0, 0.5, 1].forEach((f) => {
      const gx = labelW + f * plotW;
      el("line", { x1: gx, x2: gx, y1: legendH, y2: height - 18, class: "grid" }, svg);
      const t = el("text", { x: gx, y: height - 4, class: "axis", "text-anchor": "middle" }, svg);
      t.textContent = fmt(f * max, "");
    });
    if (chart.target) {
      const tx = x(chart.target);
      el("line", { x1: tx, x2: tx, y1: legendH, y2: height - 18, class: "target" }, svg);
      const t = el("text", { x: tx, y: legendH - 5, class: "axis", "text-anchor": "middle" }, svg);
      t.textContent = chart.targetLabel;
    }
    chart.rows.forEach((row, r) => {
      const top = legendH + r * (rowH + rowGap) + 6;
      const label = el("text", { x: labelW - 10, y: top + rowH / 2 + 4, class: "label", "text-anchor": "end" }, svg);
      label.textContent = row[0];
      row.slice(1).forEach((value, i) => {
        const y = top + i * (barH + gap);
        const w = Math.max(x(value) - labelW, 2);
        const bar = el("rect", { x: labelW, y, width: w, height: barH, rx: 4, fill: COLORS[i], class: "bar" }, svg);
        const text = `${row[0]} · ${chart.series[i]}: ${fmt(value, chart.unit)}`;
        bar.addEventListener("mousemove", (e) => showTip(e, text));
        bar.addEventListener("mouseleave", () => { tip.hidden = true; });
        const v = el("text", { x: labelW + w + 6, y: y + barH - 3, class: "value" }, svg);
        v.textContent = fmt(value, chart.unit);
      });
    });

    const caption = document.createElement("figcaption");
    const title = document.createElement("b");
    title.textContent = chart.title;
    caption.appendChild(title);
    figure.appendChild(caption);
    figure.appendChild(svg);
    const note = document.createElement("p");
    note.className = "note";
    note.textContent = chart.note;
    figure.appendChild(note);
    figure.appendChild(table(chart));
  }

  function table(chart) {
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "Show data";
    details.appendChild(summary);
    const t = document.createElement("table");
    const head = t.insertRow();
    ["", ...chart.series].forEach((h) => { const th = document.createElement("th"); th.textContent = h; head.appendChild(th); });
    chart.rows.forEach((row) => {
      const tr = t.insertRow();
      row.forEach((cell, i) => { tr.insertCell().textContent = i ? fmt(cell, chart.unit) : cell; });
    });
    details.appendChild(t);
    return details;
  }

  function fillTables() {
    const index = document.getElementById("index-table");
    window.SAH.index.forEach((row) => {
      const tr = index.insertRow();
      row.forEach((cell) => { tr.insertCell().textContent = typeof cell === "number" ? cell.toLocaleString("en") : cell; });
    });
    const bundles = document.getElementById("bundle-table");
    window.SAH.bundles.forEach((row) => {
      const tr = bundles.insertRow();
      row.forEach((cell) => { tr.insertCell().textContent = cell; });
    });
  }

  function highlightNav() {
    const links = [...document.querySelectorAll(".toc a")];
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        links.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + entry.target.id));
      });
    }, { rootMargin: "-40% 0px -55% 0px" });
    document.querySelectorAll("main section[id]").forEach((s) => observer.observe(s));
  }


  // Guided tour: a panel in the corner walks through the sections and explains how to read them.
  const STEPS = [
    ["overview", "What SearchAsHouses does", "A marketplace listing goes in; the most similar EU Safety Gate alerts, the likely hazard and a short note come out. The fact sheet sums up the measured results. A person always makes the decision."],
    ["structure", "Three processes, one set of models", "Training runs in Azure ML, serving on a Kubernetes cluster, and a weekly job adds new alerts. The tool table explains the role of Azure ML, MLflow, GitHub Actions, Kubernetes and why Kubeflow was not needed. The tree shows where each part lives in the repository."],
    ["data", "Data with version numbers", "Every dataset is a numbered data asset. Alerts are cleaned, translated and rewritten as seller-style listings, so the models learn from text that looks like what they will see."],
    ["training", "The training pipeline, step by step", "Nine numbered steps, each with its input and output. The sweep tries four settings for the hazard model; MLflow records every number; evaluate decides whether the new model may be deployed."],
    ["serving", "What runs in the cluster", "Each row is one Kubernetes object and why it exists: services, the database, the volume with the search index, and the Friday CronJob that refreshes it."],
    ["api", "How another company would use it", "Five endpoints with a typed contract. The request and response are real. The numbered list shows where SearchAsHouses fits into BelBazaar's listing flow."],
    ["automation", "Who starts what", "Each GitHub workflow has one job. 'view' opens a real run. A new model only reaches production when it beats the current one and I approve it."],
    ["dashboards", "Reading the dashboards", "Each chart answers one question; the title says which. Colours mark the series named in the legend; hover over a bar for its value; the dashed line is a target; 'Show data' opens the numbers. Below the charts, every target is set next to its result."],
    ["guardrails", "Keeping the AI note safe", "Eight checks stand between the language model and the officer. The chart counts the attack listings in the test set by the check that must stop them."],
    ["rai", "Responsible AI", "The scorecard and the error tree show where the hazard model is weak; the list explains human control, privacy, fairness and limits."],
    ["lessons", "What went wrong and how it was fixed", "Logs and versions show the real state of the system. This last table lists the main problems I hit and what fixed them. That is the end of the tour."],
  ];
  const panel = document.getElementById("tour");
  let current = 0;
  function showStep(i) {
    document.querySelectorAll(".tour-focus").forEach((n) => n.classList.remove("tour-focus"));
    current = i;
    const [id, title, text] = STEPS[i];
    const target = document.getElementById(id);
    target.querySelector("h2").classList.add("tour-focus");
    target.scrollIntoView({ behavior: "smooth", block: "start" });
    document.getElementById("tour-count").textContent = `Step ${i + 1} of ${STEPS.length}`;
    document.getElementById("tour-title").textContent = title;
    document.getElementById("tour-text").textContent = text;
    document.getElementById("tour-back").disabled = i === 0;
    document.getElementById("tour-next").textContent = i === STEPS.length - 1 ? "Finish" : "Next";
    panel.hidden = false;
  }
  function closeTour() {
    panel.hidden = true;
    document.querySelectorAll(".tour-focus").forEach((n) => n.classList.remove("tour-focus"));
  }
  document.getElementById("tour-start").addEventListener("click", () => showStep(0));
  document.getElementById("tour-next").addEventListener("click", () => (current < STEPS.length - 1 ? showStep(current + 1) : closeTour()));
  document.getElementById("tour-back").addEventListener("click", () => current > 0 && showStep(current - 1));
  document.getElementById("tour-close").addEventListener("click", closeTour);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !panel.hidden) closeTour(); });
  if (location.hash === "#tour") showStep(0); // a link to site/#tour opens the tour directly

  document.querySelectorAll("figure[data-chart]").forEach((f) => draw(f, window.SAH.charts[f.dataset.chart]));
  fillTables();
  highlightNav();
})();
