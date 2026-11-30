"use strict";

const byId = id => document.getElementById(id);
const scenarios = new Map();
for (const trace of window.FLEXPARK_TRACES) {
  const key = trace.stress ? "price-spike" : trace.config;
  if (!scenarios.has(key)) scenarios.set(key, new Map());
  scenarios.get(key).set(trace.seed, trace);
}
const timeline = byId("timeline");
const scenario = byId("scenario");
const seed = byId("seed");
const seedStatus = byId("seed-status");
const featuredRun = byId("featured-run");
const speed = byId("speed");
const play = byId("play");
const network = byId("network");
const priceChart = byId("price-chart");
const powerChart = byId("power-chart");
const euro = new Intl.NumberFormat("en-IE", { style: "currency", currency: "EUR" });
const chartColors = { price: "#9ebcfa", sell: "#ffbf74", power: "#69f0ba", limit: "#8e9ead" };
let episode, frameIndex, selectedPort, timer, cumulative;
let preferredSeed = 0;
let loadVersion = 0;
const maxSeed = 4294967295;
const exportTotal = trace => trace.frames.reduce((total, frame) =>
  total + frame.vehicles.reduce((sum, ev) => sum + (ev ? Math.max(0, -ev.kw) : 0), 0), 0
) * trace.minutes / 60;
const featured = new Map();
for (const [key, traces] of scenarios) {
  if (key === "price-spike") continue;
  for (const trace of traces.values()) {
    const kwh = exportTotal(trace);
    if (kwh > (featured.get(key)?.kwh ?? 0)) featured.set(key, { seed: trace.seed, kwh });
  }
}

const fmt = (value, decimals = 1) => (Math.abs(value) < 0.5 * 10 ** -decimals ? 0 : value).toFixed(decimals);
const percent = (value, capacity) => Math.min(100, Math.max(0, Math.round(100 * value / capacity)));
const nameOf = id => `EV ${String(id + 1).padStart(2, "0")}`;
const portName = index => `BAY ${String(index + 1).padStart(2, "0")}`;
const powerState = kw => kw > 0.01 ? "charging" : kw < -0.01 ? "export" : "idle";

function clock(index, includeDay = false) {
  const minutes = episode.start + index * episode.minutes;
  const hours = String(Math.floor(minutes / 60) % 24).padStart(2, "0");
  const rest = String(minutes % 60).padStart(2, "0");
  const days = Math.floor(minutes / 1440);
  return `${hours}:${rest}${includeDay && days ? ` +${days}d` : ""}`;
}

function loadEpisode(trace, showExport = false) {
  stop();
  episode = trace;
  timeline.max = episode.frames.length - 1;
  let totals = { payment: 0, grid: 0, wear: 0, penalty: 0, missing: 0, export: 0 };
  cumulative = episode.frames.map(frame => {
    const exported = frame.vehicles.reduce((sum, ev) => sum + (ev ? Math.max(0, -ev.kw) : 0), 0);
    totals = {
      payment: totals.payment + frame.terms.payment,
      grid: totals.grid + frame.terms.grid,
      wear: totals.wear + frame.terms.wear,
      penalty: totals.penalty + frame.terms.penalty,
      missing: totals.missing + frame.missing,
      export: totals.export + exported * episode.minutes / 60,
    };
    return totals;
  });
  const indexToShow = episode.frames.findIndex(frame =>
    (episode.stress || showExport) ? frame.vehicles.some(ev => ev && ev.kw < -0.01)
      : frame.vehicles.filter(Boolean).length >= 3 && frame.vehicles.some(ev => ev && ev.kw > 0.01)
  );
  selectedPort = null;
  const info = episode.stress
    ? `Illustrative prices and near-certain acceptance · Seed ${episode.seed}`
    : `Recorded EV2Gym run · ${episode.date} · Seed ${episode.seed} · ${episode.minutes}-minute intervals`;
  byId("scenario-note").textContent = info;
  byId("sell-legend").hidden = episode.price.every((price, step) => price === episode.sell[step]);
  // A useful initial view. Restart is available to follow the entire episode.
  setFrame(Math.max(0, indexToShow));
}

function updateFeatured() {
  const example = featured.get(scenario.value);
  featuredRun.hidden = !example;
  if (example) featuredRun.textContent = `See V2G · seed ${example.seed} · ${fmt(example.kwh, 2)} kWh`;
}

function showSeedStatus(message = "", error = false, invalid = false) {
  seedStatus.textContent = message;
  seedStatus.classList.toggle("error", error);
  seed.setAttribute("aria-invalid", String(invalid));
}

function linkToLocalRun(query) {
  showSeedStatus("Custom seeds need the Python runner. ");
  const link = document.createElement("a");
  link.href = `http://127.0.0.1:8765/?${query}`;
  link.textContent = "Open this seed in the local MPC Lab";
  seedStatus.append(link);
}

async function loadSelectedSeed(showExport = false) {
  const version = ++loadVersion;
  const key = scenario.value;
  const raw = seed.value.trim();
  const value = Number(raw);
  if (!/^\d+$/.test(raw) || !Number.isInteger(value) || value > maxSeed) {
    showSeedStatus("Enter a whole-number seed from 0 to 4,294,967,295.", true, true);
    return;
  }
  const traces = scenarios.get(key);
  const recorded = traces.get(value);
  if (recorded) {
    preferredSeed = value;
    showSeedStatus();
    loadEpisode(recorded, showExport);
    return;
  }
  const query = new URLSearchParams({ scenario: key, seed: value });
  if (window.location.protocol === "file:") {
    linkToLocalRun(query);
    return;
  }
  stop();
  showSeedStatus(`Running EV2Gym for seed ${value}…`);
  try {
    const response = await fetch(`/api/episode?${query}`);
    if (version !== loadVersion) return;
    if (response.status === 404 || !response.headers.get("Content-Type")?.includes("application/json")) {
      linkToLocalRun(query);
      return;
    }
    const trace = await response.json();
    if (!response.ok) throw new Error(trace.error || "The episode could not be generated.");
    if (version !== loadVersion) return;
    traces.set(value, trace);
    preferredSeed = value;
    showSeedStatus();
    loadEpisode(trace, showExport);
  } catch (error) {
    if (version === loadVersion) showSeedStatus(error.message, true);
  }
}

function stop() {
  clearInterval(timer);
  timer = null;
  play.innerHTML = "▶ <span>Play</span>";
}

function start() {
  if (frameIndex === episode.frames.length - 1) setFrame(0);
  play.innerHTML = "Ⅱ <span>Pause</span>";
  timer = setInterval(() => {
    setFrame(frameIndex + 1);
    if (frameIndex === episode.frames.length - 1) stop();
  }, 650 / Number(speed.value));
}

function bayMarkup(ev, index) {
  const state = ev ? powerState(ev.kw) : "empty";
  const content = ev ? `
    <span class="bay-main"><strong>${nameOf(ev.id)}</strong><i class="car" aria-hidden="true"></i></span>
    <span class="battery" aria-hidden="true"><em style="width:${percent(ev.energy, ev.capacity)}%"></em><b style="left:${percent(ev.target, ev.capacity)}%"></b></span>
    <span class="bay-bottom"><strong>${percent(ev.energy, ev.capacity)}%</strong><span>${state === "idle" ? "Idle" : `${fmt(ev.kw)} kW`}</span></span>`
    : '<span class="bay-bottom">Available</span>';
  const label = ev ? `${portName(index)}, ${nameOf(ev.id)}, ${percent(ev.energy, ev.capacity)}% charged, ${fmt(ev.kw)} kW`
    : `${portName(index)}, available`;
  return `<button class="bay ${state}" type="button" data-port="${index}" aria-label="${label}" aria-pressed="${selectedPort === index}">
    <span class="bay-top"><span>${portName(index)}</span>${ev?.contract === "c" ? "<span>V2G</span>" : ""}</span>${content}</button>`;
}

function renderNetwork(frame) {
  network.innerHTML = frame.grid.map((tr, i) => {
    const state = powerState(tr.kw);
    const flow = state === "idle" ? "Balanced" : state === "export" ? "To grid" : "From grid";
    const bays = frame.vehicles.map((ev, index) => episode.ports[index] === i ? bayMarkup(ev, index) : "").join("");
    return `<div class="grid-connection">
      <div class="network-node"><span class="node-icon" aria-hidden="true">∿</span><span><strong>Utility grid</strong><small>${fmt(Math.abs(tr.kw))} kW · ${flow}</small></span></div>
      <div class="flow ${state} ${state === "idle" ? "" : "active"} ${state === "export" ? "reverse" : ""}">${flow}</div>
      <div class="network-node"><span class="node-icon" aria-hidden="true">▤</span><span><strong>Transformer ${i + 1}</strong><small>${fmt(tr.kw)} kW · limits ${fmt(tr.lower, 0)} to ${fmt(tr.upper, 0)} kW</small></span></div>
    </div><div class="tree" aria-hidden="true"></div><div class="bays">${bays}</div>`;
  }).join("");
  const count = frame.vehicles.filter(Boolean).length;
  byId("occupancy").textContent = `${count} / ${frame.vehicles.length} connected`;
  renderVehicle(frame);
}

function renderVehicle(frame) {
  const detail = byId("vehicle-detail");
  if (selectedPort === null) {
    detail.textContent = "Select a bay to inspect its battery and MPC command.";
    return;
  }
  const ev = frame.vehicles[selectedPort];
  if (!ev) {
    detail.innerHTML = `<strong>${portName(selectedPort)}</strong> is available during this interval.`;
    return;
  }
  detail.innerHTML = `<strong>${nameOf(ev.id)} · ${portName(selectedPort)}</strong> · ${ev.contract === "c" ? "Flexible contract · V2G permitted" : "Default contract"}
    <dl><div><dt>Battery start and end</dt><dd>${fmt(ev.before)} to ${fmt(ev.energy)} / ${fmt(ev.capacity)} kWh</dd></div>
    <div><dt>Guaranteed at departure</dt><dd>${fmt(ev.target)} kWh</dd></div>
    <div><dt>Applied power</dt><dd>${fmt(ev.kw)} kW</dd></div>
    <div><dt>Requested charger fraction</dt><dd>${fmt(ev.command * 100)}%</dd></div>
    <div><dt>Arrival</dt><dd>${clock(ev.arrival, true)}</dd></div>
    <div><dt>Declared departure</dt><dd>${clock(ev.departure, true)}</dd></div></dl>`;
}

function eventText(event) {
  const ev = nameOf(event.ev);
  if (event.type === "arrival") return `${ev} arrived at ${portName(event.port)}`;
  if (event.type === "contract") {
    const result = event.accepted ? "accepted V2G" : event.offered ? "declined V2G" : "kept default contract";
    return `${ev} ${result}`;
  }
  return `${ev} departed · ${event.missing_kwh > .01 ? `${fmt(event.missing_kwh, 2)} kWh unmet` : "guarantee met"}`;
}

function renderMetrics() {
  const totals = cumulative[frameIndex];
  const profit = totals.payment + totals.grid - totals.wear - totals.penalty;
  byId("profit").textContent = euro.format(profit);
  byId("profit").className = `profit mono ${profit < 0 ? "negative" : "positive"}`;
  for (const key of ["payment", "grid", "wear", "penalty"]) {
    const value = ["wear", "penalty"].includes(key) && totals[key] ? -totals[key] : totals[key];
    byId(key).textContent = euro.format(value);
  }
  byId("missing").textContent = `${fmt(totals.missing, 2)} kWh unmet`;
  byId("exported").textContent = `${fmt(totals.export, 2)} kWh V2G`;
  const visible = episode.frames.slice(0, frameIndex + 1).flatMap(frame => frame.events).slice(-9).reverse();
  byId("events").innerHTML = visible.length
    ? visible.map(event => `<li><time>${clock(event.t, true)}</time><span>${eventText(event)}</span></li>`).join("")
    : '<li class="no-event">No arrivals yet.</li>';
}

function plot(canvas, series, decimals) {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const right = width - 53;
  const all = series.flatMap(line => line.values);
  const min = Math.min(0, ...all), max = Math.max(...all, 0);
  const x = index => 4 + index / (episode.frames.length - 1) * (right - 4);
  const y = value => height - 10 - (value - min) / (max - min || 1) * (height - 20);
  ctx.fillStyle = "#819cac13";
  ctx.fillRect(x(frameIndex), 0, right - x(frameIndex), height);
  ctx.font = "12px Consolas, monospace";
  ctx.textBaseline = "middle";
  for (const level of new Set([min, (max + min) / 2, max])) {
    const lineY = y(level);
    ctx.strokeStyle = "#263442";
    ctx.beginPath();
    ctx.moveTo(4, lineY);
    ctx.lineTo(right, lineY);
    ctx.stroke();
    ctx.fillStyle = "#a0b0bf";
    ctx.fillText(fmt(level, decimals), right + 7, lineY);
  }
  for (const { values, color, dashed, step } of series) {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = dashed ? 1 : 1.8;
    ctx.setLineDash(dashed ? [4, 4] : []);
    values.forEach((value, index) => {
      if (index === 0) ctx.moveTo(x(index), y(value));
      else {
        if (step) ctx.lineTo(x(index), y(values[index - 1]));
        ctx.lineTo(x(index), y(value));
      }
    });
    ctx.stroke();
  }
  ctx.lineWidth = 1;
  ctx.setLineDash([]);
  ctx.strokeStyle = "#edf3f7";
  ctx.beginPath();
  ctx.moveTo(x(frameIndex), 0);
  ctx.lineTo(x(frameIndex), height);
  ctx.stroke();
  for (const { values, color, dashed } of series.filter(line => !line.dashed)) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x(frameIndex), y(values[frameIndex]), 3.5, 0, 2 * Math.PI);
    ctx.fill();
  }
}

function renderCharts() {
  const frame = episode.frames[frameIndex];
  const gridSum = (item, key) => item.grid.reduce((sum, tr) => sum + tr[key], 0);
  const prices = [{ values: episode.price, color: chartColors.price, step: true }];
  if (!byId("sell-legend").hidden) prices.push({ values: episode.sell, color: chartColors.sell, step: true });
  plot(priceChart, prices, 2);
  plot(powerChart, ["lower", "upper", "kw"].map(key => ({
    values: episode.frames.map(item => gridSum(item, key)),
    color: key === "kw" ? chartColors.power : chartColors.limit,
    dashed: key !== "kw",
  })), 0);
  byId("chart-values").textContent = `${clock(frameIndex, true)} · €${fmt(episode.price[frameIndex], 3)}/kWh · ${fmt(gridSum(frame, "kw"))} kW`;
  byId("chart-times").innerHTML = [0, .25, .5, .75, 1].map(fraction =>
    `<span>${clock(Math.round(fraction * (episode.frames.length - 1)), true)}</span>`).join("");
}

function setFrame(index) {
  frameIndex = Math.max(0, Math.min(episode.frames.length - 1, index));
  timeline.value = frameIndex;
  timeline.setAttribute("aria-valuetext", `${clock(frameIndex, true)}, step ${frameIndex + 1}`);
  byId("clock").textContent = clock(frameIndex, true);
  byId("step").textContent = `Step ${frameIndex + 1} / ${episode.frames.length}`;
  byId("prev").disabled = frameIndex === 0;
  byId("next").disabled = frameIndex === episode.frames.length - 1;
  const previouslyFocused = document.activeElement?.dataset.port;
  renderNetwork(episode.frames[frameIndex]);
  if (previouslyFocused !== undefined) network.querySelector(`[data-port="${previouslyFocused}"]`)?.focus({ preventScroll: true });
  renderMetrics();
  renderCharts();
}

scenario.replaceChildren(...Array.from(scenarios, ([key, traces]) =>
  new Option(traces.values().next().value.name, key)
));
scenario.addEventListener("change", () => {
  updateFeatured();
  seed.value = String(preferredSeed);
  loadSelectedSeed();
});
byId("episode-form").addEventListener("submit", event => {
  event.preventDefault();
  loadSelectedSeed();
});
featuredRun.addEventListener("click", () => {
  seed.value = String(featured.get(scenario.value).seed);
  loadSelectedSeed(true);
});
timeline.addEventListener("input", () => { stop(); setFrame(Number(timeline.value)); });
byId("reset").addEventListener("click", () => { stop(); setFrame(0); });
byId("prev").addEventListener("click", () => { stop(); setFrame(frameIndex - 1); });
byId("next").addEventListener("click", () => { stop(); setFrame(frameIndex + 1); });
play.addEventListener("click", () => timer ? stop() : start());
speed.addEventListener("change", () => {
  if (timer) { stop(); start(); }
});
network.addEventListener("click", event => {
  const bay = event.target.closest("[data-port]");
  if (!bay) return;
  selectedPort = Number(bay.dataset.port);
  network.querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
  bay.setAttribute("aria-pressed", "true");
  renderVehicle(episode.frames[frameIndex]);
});
for (const canvas of [priceChart, powerChart]) {
  canvas.addEventListener("click", event => {
    stop();
    setFrame(Math.round((event.offsetX - 4) / (canvas.clientWidth - 57) * (episode.frames.length - 1)));
  });
}
window.addEventListener("resize", renderCharts);
const query = new URLSearchParams(window.location.search);
if (scenarios.has(query.get("scenario"))) scenario.value = query.get("scenario");
updateFeatured();
loadEpisode(scenarios.get(scenario.value).get(0));
if (query.has("seed")) {
  seed.value = query.get("seed");
  loadSelectedSeed();
}
