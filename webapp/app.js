"use strict";

const $ = (id) => document.getElementById(id);
const defaults = new Set(["contract-mpc", "soft-q", "price-aware"]);
const series = {
  ev_kw: { label: "EV power · kW", description: "Positive power charges EVs. Negative power sends energy to the grid." },
  J: { label: "Objective J · €", description: "Cumulative operating profit after guarantee penalties." },
  price: { label: "Grid buying price · €/kWh", description: "All controllers face the same electricity price on the sampled day." },
};
const dash = "—";
const euros = new Intl.NumberFormat("en-IE", { style: "currency", currency: "EUR" });
let policies = new Map();
let runs = new Map();
let inspector = null;
let guard = 0;
let currentFile;
let playback;
let chartGeometry;
let loading = false;

function element(tag, content, className) {
  const node = document.createElement(tag);
  if (content != null) node.textContent = content;
  if (className) node.className = className;
  return node;
}

const money = (value) => value == null ? dash : euros.format(value);
const percent = (value) => value == null ? dash : value.toFixed(2) + "%";
const amount = (value, unit) => value == null ? dash : value.toFixed(2) + " " + unit;

function status(message, isError = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", isError);
}

function swatch(key) {
  const dot = element("span", null, "swatch");
  dot.style.setProperty("--series", policies.get(key).color);
  dot.setAttribute("aria-hidden", "true");
  return dot;
}

function policyLabel(key) {
  const label = element("span", null, "key");
  label.append(swatch(key), policies.get(key).name);
  return label;
}

function clock(run, step) {
  const [hours, minutes] = run.date.slice(11, 16).split(":").map(Number);
  const absolute = hours * 60 + minutes + step * run.stepMinutes;
  const time = absolute % 1440;
  return String(Math.floor(time / 60)).padStart(2, "0") + ":" + String(time % 60).padStart(2, "0")
    + (absolute >= 1440 ? " +1d" : "");
}

function stopPlayback() {
  clearInterval(playback);
  playback = undefined;
  $("play").textContent = "▶ Play";
}

function selectedFrame() {
  const run = runs.get(inspector);
  return run?.frames[Number($("timeline").value) - 1];
}

function frameEvents(frame) {
  if (!frame) return ["Run a simulation to see arrivals and departures."];
  const count = frame.events.filter((event) => event.type === "arrival").length;
  const list = count ? [count === 1 ? "One vehicle arrived." : count + " vehicles arrived."] : [];
  for (const event of frame.events) {
    if (event.type === "contract") list.push(event.accepted ? "Flexibility offer accepted." : "Flexibility offer declined.");
    if (event.type === "departure") {
      list.push("Departure · " + percent(event.satisfaction * 100) + " satisfaction"
        + (event.missing_kwh > .01 ? " · " + amount(event.missing_kwh, "kWh") + " short" : ""));
    }
  }
  return list.length ? list : ["No arrivals, offers, or departures."];
}

function renderFrame() {
  const run = runs.get(inspector);
  const frame = selectedFrame();
  const ports = frame?.ports ?? Array(10).fill(null);
  $("clock").textContent = frame ? clock(run, frame.step) + " · " + frame.step + " / " + run.frames.length : "Step —";
  $("occupancy").textContent = (frame ? ports.filter(Boolean).length : dash) + " / " + ports.length;
  $("frame-power").textContent = amount(frame?.ev_kw, "kW");
  $("frame-price").textContent = frame ? "€" + frame.price.toFixed(3) + "/kWh" : dash;
  $("ports").replaceChildren(...ports.map((port, index) => {
    const name = "Port " + (index + 1);
    const battery = port ? Math.round(port.soc * 100) + "%" : dash;
    const slot = element("div", name, "port" + (port ? " active" : "") + (port?.v2g ? " v2g" : ""));
    slot.title = name + (port ? " · " + battery + " state of charge" + (port.v2g ? " · V2G permitted" : "") : " · Empty");
    slot.append(element("b", battery));
    return slot;
  }));
  $("events").replaceChildren(...frameEvents(frame).map((event) => element("li", event)));
  drawChart();
}

function renderRuns() {
  const active = runs.get(inspector);
  const s = active?.summary ?? {};
  $("metric-j").textContent = money(s.J);
  $("metric-sat").textContent = percent(s.satisfaction_pct);
  $("metric-v2g").textContent = amount(s.v2g_kwh, "kWh");
  $("metric-missing").textContent = amount(s.missing_kwh, "kWh");
  $("inspect").disabled = !active;
  $("inspect").replaceChildren(...(runs.size ? [...runs.keys()].map((key) => new Option(policies.get(key).name, key))
    : [new Option("Waiting for a run")]));
  if (active) $("inspect").value = inspector;
  $("timeline").disabled = !active;
  $("play").disabled = !active;
  if (active) $("timeline").max = active.frames.length;

  const mode = $("chart-mode").value;
  const keys = mode === "price" ? [] : [...runs.keys()];
  $("legend").replaceChildren(...keys.map((key) => {
    const li = element("li");
    li.append(policyLabel(key));
    return li;
  }));
  if (mode === "price" && active) {
    const li = element("li", "Shared grid buying price", "key");
    $("legend").append(li);
  }
  $("chart-description").textContent = series[mode].description;

  const rows = [...runs.values()].map(({ id, summary }) => {
    const row = element("tr");
    const label = element("td");
    label.append(policyLabel(id));
    row.append(label, ...[
      money(summary.J), money(summary.net_profit), percent(summary.satisfaction_pct),
      summary.accepted ?? dash, amount(summary.missing_kwh, "kWh"),
    ].map((value) => element("td", value)));
    return row;
  });
  if (!rows.length) {
    const row = element("tr");
    const cell = element("td", "Results appear here after each controller finishes.");
    cell.colSpan = 6;
    row.append(cell);
    rows.push(row);
  }
  $("comparison-rows").replaceChildren(...rows);
  renderFrame();
}

function drawChart() {
  const canvas = $("chart");
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  ctx.font = "13px Segoe UI, sans-serif";
  ctx.fillStyle = "#516771";
  const run = runs.get(inspector);
  if (!run) {
    chartGeometry = null;
    ctx.textAlign = "center";
    ctx.fillText("Run a simulation to chart the charging day.", width / 2, height / 2);
    return;
  }
  const mode = $("chart-mode").value;
  const data = mode === "price" ? [run] : [...runs.values()];
  const values = data.flatMap((item) => item.frames.map((frame) => frame[mode]));
  if (mode === "ev_kw") values.push(...run.frames.flatMap((frame) => [frame.limit, -frame.limit]));
  const lower = Math.min(0, ...values);
  const upper = Math.max(0, ...values);
  const interval = (upper - lower || 1) / 5;
  const digits = mode === "price" ? 2 : 0;
  const left = 58, right = width - 17, top = 29, bottom = height - 31;
  const n = run.frames.length;
  const x = (i) => left + (right - left) * i / Math.max(1, n - 1);
  const y = (value) => bottom - (bottom - top) * (value - lower) / (upper - lower || 1);
  chartGeometry = { left, right, n };
  ctx.textAlign = "left";
  ctx.fillText(series[mode].label, left, 16);
  for (let i = 0; i <= 5; i++) {
    const value = lower + interval * i;
    if (value > upper && upper === lower) break;
    const plotY = y(value);
    segment(ctx, left, plotY, right, plotY, "#e1ebe5");
    ctx.textAlign = "right";
    ctx.fillText(value.toFixed(digits), left - 8, plotY + 4);
  }
  const labels = width < 480 ? 4 : 7;
  for (let i = 0; i <= labels; i++) {
    const index = Math.round((n - 1) * i / labels);
    const plotX = x(index);
    segment(ctx, plotX, top, plotX, bottom, "#edf2ee");
    ctx.textAlign = i === labels ? "right" : "center";
    ctx.fillText(clock(run, run.frames[index].step).split(" ")[0], plotX, bottom + 20);
  }
  if (mode === "ev_kw") {
    ctx.setLineDash([6, 5]);
    segment(ctx, left, y(0), right, y(0), "#a4b6b0");
    segment(ctx, left, y(run.frames[0].limit), right, y(run.frames[0].limit), "#829994");
    ctx.setLineDash([]);
  }
  const cursor = Number($("timeline").value) - 1;
  segment(ctx, x(cursor), top, x(cursor), bottom, "#677e79", 1.2);
  for (const item of data) {
    const color = mode === "price" ? "#287e69" : policies.get(item.id).color;
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = item.id === inspector ? 2.6 : 1.7;
    ctx.globalAlpha = item.id === inspector ? 1 : .75;
    item.frames.forEach((frame, i) => {
      const method = i ? "lineTo" : "moveTo";
      ctx[method](x(i), y(frame[mode]));
    });
    ctx.stroke();
    ctx.globalAlpha = 1;
    if (item.id === inspector) {
      ctx.beginPath();
      ctx.arc(x(cursor), y(item.frames[cursor][mode]), 4.5, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
    }
  }
}

function segment(ctx, x1, y1, x2, y2, color, width = 1) {
  ctx.beginPath();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
}

function updateFromRun(message, site) {
  if (message.kind === "running") {
    status("Running " + policies.get(message.id).name + "… · " + runs.size + " complete");
  } else if (message.kind === "result") {
    const first = runs.size === 0;
    const result = message.data;
    runs.set(result.id, result);
    if (first) {
      inspector = result.id;
      const firstArrival = result.frames.findIndex((frame) => frame.ports.some(Boolean)) + 1;
      $("timeline").max = result.frames.length;
      $("timeline").value = firstArrival || 1;
    }
    $("run-context").textContent = site + " · Seed " + $("seed").value + " · " + result.date.slice(0, 10)
      + " · " + $("noise").value + " min departure uncertainty";
    renderRuns();
  }
}

function lockSettings(flag) {
  $("run").disabled = flag;
  $("run").textContent = flag ? "Running…" : "Run simulation";
  for (const item of $("settings").querySelectorAll("input, select")) {
    item.disabled = flag || item.dataset.unavailable === "yes";
  }
}

async function runSimulation(event) {
  event?.preventDefault();
  if (loading || !$("settings").reportValidity()) return;
  const selected = [...$("policy-options").querySelectorAll("input:checked:not(:disabled)")].map((node) => node.value);
  if (!selected.length) {
    status("Select at least one controller.", true);
    return;
  }
  const payload = { site: $("site").value, seed: Number($("seed").value), noise: Number($("noise").value), policies: selected };
  const site = $("site").selectedOptions[0].textContent;
  loading = true;
  lockSettings(true);
  stopPlayback();
  runs = new Map();
  inspector = null;
  $("run-context").textContent = "Preparing matched sessions…";
  renderRuns();
  status("Preparing simulation…");
  const failures = [];
  try {
    const response = await fetch("/api/run", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload) });
    if (!response.ok) throw new Error((await response.json()).error);
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let complete = false;
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (!line) continue;
        const message = JSON.parse(line);
        if (message.kind === "error") failures.push(policies.get(message.id).name + ": " + message.message);
        else if (message.kind === "complete") complete = true;
        else updateFromRun(message, site);
      }
      if (done) break;
    }
    if (!complete) throw new Error("The simulation connection ended before completion.");
    status(failures.length ? failures.join(" · ") : "Replay ready · " + runs.size + (runs.size === 1 ? " controller" : " controllers"),
      failures.length > 0);
    if (!runs.size) $("run-context").textContent = "No controller completed this run.";
  } catch (error) {
    status(error.message || "The simulation could not run.", true);
    if (!runs.size) $("run-context").textContent = "Simulation results are unavailable.";
  } finally {
    loading = false;
    lockSettings(false);
  }
}

const pythonToken = /(#.*$)|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|\b(def|class|from|import|as|return|if|elif|else|for|while|in|not|and|or|is|None|True|False|try|except|with|raise|continue|break|finally|assert|lambda)\b|\b(\d+(?:\.\d+)?)\b/gm;
function showSource(file) {
  currentFile = file;
  const code = $("source-code");
  const fragment = document.createDocumentFragment();
  let cursor = 0;
  for (const match of file.text.matchAll(pythonToken)) {
    fragment.append(file.text.slice(cursor, match.index));
    const index = match.slice(1).findIndex((token) => token != null);
    fragment.append(element("span", match[0], ["py-comment", "py-str", "py-key", "py-number"][index]));
    cursor = match.index + match[0].length;
  }
  fragment.append(file.text.slice(cursor));
  code.replaceChildren(fragment);
  code.parentElement.scrollTop = 0;
  $("source-path").textContent = file.path;
  $("copy").disabled = false;
  $("copy").textContent = "Copy code";
  for (const button of $("source-files").children) {
    button.setAttribute("aria-pressed", String(button.dataset.path === file.path));
  }
}

async function chooseSource(key) {
  const requested = ++guard;
  $("source-description").textContent = policies.get(key).description;
  $("source-files").replaceChildren();
  $("source-code").textContent = "Loading source…";
  $("copy").disabled = true;
  for (const button of $("source-options").children) {
    button.setAttribute("aria-pressed", String(button.dataset.policy === key));
  }
  try {
    const response = await fetch("/api/source/" + key);
    if (!response.ok) throw new Error("Could not read the local source file.");
    const files = await response.json();
    if (requested !== guard) return;
    $("source-files").replaceChildren(...files.map((file) => {
      const button = element("button", file.path.split("/").pop());
      button.type = "button";
      button.dataset.path = file.path;
      button.addEventListener("click", () => showSource(file));
      return button;
    }));
    showSource(files[0]);
  } catch (error) {
    if (requested === guard) $("source-code").textContent = error.message;
  }
}

async function initialize() {
  try {
    const response = await fetch("/api/options");
    if (!response.ok) throw new Error("The local simulator could not load its controllers.");
    for (const policy of await response.json()) {
      policies.set(policy.id, policy);
      const chip = element("label", null, "chip");
      const box = element("input");
      box.type = "checkbox";
      box.value = policy.id;
      box.disabled = Boolean(policy.unavailable);
      box.dataset.unavailable = box.disabled ? "yes" : "no";
      box.checked = defaults.has(policy.id) && !box.disabled;
      chip.title = policy.unavailable || policy.description;
      chip.append(box, policy.name + (policy.unavailable ? " (setup required)" : ""));
      $("policy-options").append(chip);
      if (policy.id === "empc" && policy.unavailable) {
        $("solver-help").textContent = policy.name + " · " + policy.unavailable;
        $("solver-help").hidden = false;
      }
      const tab = element("button", policy.name);
      tab.type = "button";
      tab.dataset.policy = policy.id;
      tab.addEventListener("click", () => chooseSource(policy.id));
      $("source-options").append(tab);
    }
    $("run").disabled = false;
    chooseSource("contract-mpc");
    runSimulation();
  } catch (error) {
    status(error.message, true);
  }
}

$("settings").addEventListener("submit", runSimulation);
$("noise").addEventListener("input", () => { $("noise-value").textContent = $("noise").value + " min"; });
$("inspect").addEventListener("change", () => { inspector = $("inspect").value; renderRuns(); });
$("chart-mode").addEventListener("change", renderRuns);
$("timeline").addEventListener("input", renderFrame);
$("play").addEventListener("click", () => {
  if (playback) { stopPlayback(); return; }
  const timeline = $("timeline");
  if (timeline.value === timeline.max) timeline.value = 1;
  $("play").textContent = "Pause";
  renderFrame();
  playback = setInterval(() => {
    if (timeline.value === timeline.max) { stopPlayback(); return; }
    timeline.value = Number(timeline.value) + 1;
    renderFrame();
  }, 170);
});
$("chart").addEventListener("click", (event) => {
  if (!chartGeometry) return;
  const { left, right, n } = chartGeometry;
  const fraction = (event.offsetX - left) / (right - left);
  $("timeline").value = Math.min(n, Math.max(1, Math.round(fraction * (n - 1)) + 1));
  renderFrame();
});
$("copy").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(currentFile.text);
    $("copy").textContent = "Copied";
  } catch {
    const range = document.createRange();
    range.selectNodeContents($("source-code"));
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(range);
    $("copy").textContent = "Code selected";
  }
});
new ResizeObserver(drawChart).observe($("chart"));
renderFrame();
initialize();
