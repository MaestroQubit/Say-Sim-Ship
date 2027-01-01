const svgNS = "http://www.w3.org/2000/svg";
const mapElement = document.querySelector("#map");
const stateElement = document.querySelector("#system-state");
const stateLabel = document.querySelector("#state-label");
const feedbackElement = document.querySelector("#feedback");
const commandInput = document.querySelector("#command-input");
const sendButton = document.querySelector("#send-button");
const stopButton = document.querySelector("#stop-button");
const resetButton = document.querySelector("#reset-button");

let lastSnapshot;
let requestInFlight = false;
let refreshInFlight = false;

function svg(tag, attributes = {}) {
  const element = document.createElementNS(svgNS, tag);
  for (const [name, value] of Object.entries(attributes)) {
    element.setAttribute(name, value);
  }
  return element;
}

function addText(parent, x, y, text, options = {}) {
  const element = svg("text", {
    x,
    y,
    fill: options.fill || "#435148",
    "font-size": options.size || 11,
    "font-family": "DM Sans, Segoe UI, sans-serif",
    "font-weight": options.weight || 600,
    "text-anchor": options.anchor || "middle",
    "dominant-baseline": "central",
  });
  element.textContent = text;
  parent.append(element);
}

function mapPoint(point, size) {
  const scale = 600 / size;
  return [point[0] * scale, 600 - point[1] * scale];
}

function renderMap(snapshot) {
  const { arena, pose, estimated_pose: estimated, rays, trail, goal, ray_max: rayMax } = snapshot;
  const size = arena.size;
  const scale = 600 / size;
  mapElement.replaceChildren();
  mapElement.setAttribute("viewBox", "0 0 600 600");

  mapElement.append(svg("rect", { x: 0, y: 0, width: 600, height: 600, rx: 12, fill: "#f7f9f6" }));
  for (let i = 0; i <= 6; i += 1) {
    const position = i * 100;
    mapElement.append(svg("line", { x1: position, y1: 0, x2: position, y2: 600, stroke: "#e9eee9", "stroke-width": 1 }));
    mapElement.append(svg("line", { x1: 0, y1: position, x2: 600, y2: position, stroke: "#e9eee9", "stroke-width": 1 }));
  }

  for (const [cx, cy, width, height] of arena.boxes) {
    mapElement.append(svg("rect", {
      x: (cx - width / 2) * scale,
      y: 600 - (cy + height / 2) * scale,
      width: width * scale,
      height: height * scale,
      rx: 7,
      fill: "#89958d",
    }));
  }

  const targetColors = { red: "#e1746f", blue: "#6394cf", green: "#67a87d" };
  for (const [name, point] of Object.entries(arena.targets)) {
    const [x, y] = mapPoint(point, size);
    mapElement.append(svg("rect", { x: x - 15, y: y - 15, width: 30, height: 30, rx: 9, fill: targetColors[name] || "#8c9a90" }));
    addText(mapElement, x, y, name[0].toUpperCase(), { fill: "#fff", size: 12, weight: 700 });
    addText(mapElement, x, y + 26, name, { fill: targetColors[name] || "#65736a", size: 10 });
  }

  const [homeX, homeY] = mapPoint(arena.home, size);
  mapElement.append(svg("circle", { cx: homeX, cy: homeY, r: 17, fill: "none", stroke: "#52675a", "stroke-width": 2, "stroke-dasharray": "4 4" }));
  addText(mapElement, homeX, homeY + 27, "HOME", { fill: "#52675a", size: 9, weight: 700 });

  if (trail.length > 1) {
    const points = trail.map((point) => mapPoint(point, size).join(",")).join(" ");
    mapElement.append(svg("polyline", { points, fill: "none", stroke: "#e6a845", "stroke-width": 3, "stroke-linecap": "round", "stroke-linejoin": "round", opacity: ".72" }));
  }

  const [x, y] = mapPoint(pose, size);
  const [estimateX, estimateY] = mapPoint(estimated, size);
  mapElement.append(svg("circle", { cx: estimateX, cy: estimateY, r: 18, fill: "none", stroke: "#909e94", "stroke-width": 2, "stroke-dasharray": "3 4" }));

  if (goal) {
    const [goalX, goalY] = mapPoint(goal, size);
    mapElement.append(svg("circle", { cx: goalX, cy: goalY, r: 9, fill: "none", stroke: "#344d3c", "stroke-width": 2, "stroke-dasharray": "3 3" }));
  }

  for (let index = 0; index < rays.length; index += 1) {
    const angle = pose[2] + ((index - 3) * Math.PI) / 6;
    const distance = Math.min(rays[index], rayMax);
    const endpoint = mapPoint([pose[0] + distance * Math.cos(angle), pose[1] + distance * Math.sin(angle)], size);
    mapElement.append(svg("line", {
      x1: x,
      y1: y,
      x2: endpoint[0],
      y2: endpoint[1],
      stroke: "#df8a66",
      "stroke-width": 1.5,
      opacity: ".54",
    }));
  }

  mapElement.append(svg("circle", { cx: x, cy: y, r: 15, fill: "#e9ab4e", stroke: "#fff", "stroke-width": 3 }));
  mapElement.append(svg("line", {
    x1: x,
    y1: y,
    x2: x + 23 * Math.cos(pose[2]),
    y2: y - 23 * Math.sin(pose[2]),
    stroke: "#4b4534",
    "stroke-width": 3,
    "stroke-linecap": "round",
  }));
}

function renderSensors(rays, rayMax) {
  const labels = ["−90°", "−60°", "−30°", "Front", "+30°", "+60°", "+90°"];
  const container = document.querySelector("#sensor-list");
  container.replaceChildren();
  rays.forEach((distance, index) => {
    const item = document.createElement("div");
    item.className = "sensor";
    const label = document.createElement("span");
    label.className = "sensor-label";
    label.textContent = labels[index];
    const track = document.createElement("span");
    track.className = "sensor-track";
    const fill = document.createElement("span");
    fill.className = "sensor-fill";
    fill.style.height = `${Math.max(4, Math.min(100, (distance / rayMax) * 100))}%`;
    fill.style.background = distance < 0.35 ? "#dc7568" : distance < 0.7 ? "#dda44e" : "#79b58d";
    track.append(fill);
    const value = document.createElement("span");
    value.className = "sensor-value";
    value.textContent = distance.toFixed(2);
    item.append(label, track, value);
    container.append(item);
  });
}

function renderResults(results) {
  const list = document.querySelector("#results-list");
  list.replaceChildren();
  if (!results.length) {
    const empty = document.createElement("li");
    empty.className = "empty-result";
    empty.textContent = "Your destinations will show up here.";
    list.append(empty);
    return;
  }
  for (const item of results) {
    const row = document.createElement("li");
    const label = document.createElement("span");
    label.className = "result-label";
    label.textContent = item.label;
    const result = document.createElement("span");
    result.textContent = item.result;
    row.append(label, result);
    list.append(row);
  }
}

function render(snapshot) {
  lastSnapshot = snapshot;
  const states = {
    idle: "Ready",
    running: "Robot moving",
    stopping: "Stopping…",
    stopped: "Stopped",
    complete: "Run complete",
    error: "Needs attention",
  };
  stateElement.dataset.state = snapshot.status;
  stateLabel.textContent = states[snapshot.status] || snapshot.status;
  stopButton.disabled = !["running", "stopping"].includes(snapshot.status);
  sendButton.disabled = snapshot.status === "running" || snapshot.status === "stopping";
  commandInput.disabled = sendButton.disabled;
  resetButton.disabled = sendButton.disabled;
  document.querySelectorAll(".suggestion").forEach((button) => {
    button.disabled = sendButton.disabled;
  });

  document.querySelector("#robot-message").textContent = snapshot.message;
  document.querySelector("#intent-badge").textContent = snapshot.intent || "—";
  document.querySelector("#current-goal").textContent = snapshot.current_goal?.label || "None";
  document.querySelector("#position-readout").textContent = `${snapshot.pose[0].toFixed(2)}, ${snapshot.pose[1].toFixed(2)} m`;
  document.querySelector("#confidence-readout").textContent = snapshot.confidence === null ? "—" : `${Math.round(snapshot.confidence * 100)}%`;
  document.querySelector("#last-command").textContent = snapshot.command || "—";
  renderMap(snapshot);
  renderSensors(snapshot.rays, snapshot.ray_max);
  renderResults(snapshot.results);
}

async function request(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", ...options.headers },
  });
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || `Request failed (${response.status}).`);
  }
  return payload;
}

async function refresh() {
  if (refreshInFlight) return;
  refreshInFlight = true;
  try {
    render(await request("/api/status"));
    if (feedbackElement.dataset.kind === "connection") {
      feedbackElement.textContent = "";
      delete feedbackElement.dataset.kind;
    }
  } catch (error) {
    feedbackElement.textContent = `Could not connect to the simulator: ${error.message}`;
    feedbackElement.dataset.kind = "connection";
  } finally {
    refreshInFlight = false;
  }
}

document.querySelector("#command-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (requestInFlight || !commandInput.value.trim()) return;
  requestInFlight = true;
  feedbackElement.textContent = "";
  try {
    const snapshot = await request("/api/command", {
      method: "POST",
      body: JSON.stringify({ command: commandInput.value }),
    });
    render(snapshot);
    commandInput.value = "";
  } catch (error) {
    feedbackElement.textContent = error.message;
  } finally {
    requestInFlight = false;
  }
});

document.querySelectorAll(".suggestion").forEach((button) => {
  button.addEventListener("click", () => {
    commandInput.value = button.dataset.command;
    commandInput.focus();
  });
});

stopButton.addEventListener("click", async () => {
  try {
    render(await request("/api/stop", { method: "POST", body: "{}" }));
    feedbackElement.textContent = "";
  } catch (error) {
    feedbackElement.textContent = error.message;
  }
});

resetButton.addEventListener("click", async () => {
  try {
    render(await request("/api/reset", { method: "POST", body: "{}" }));
    feedbackElement.textContent = "";
  } catch (error) {
    feedbackElement.textContent = error.message;
  }
});

refresh();
window.setInterval(refresh, 300);
